"""FastAPI application entry point."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gale_shapley_algorithm._api.routes import router

MAX_REQUEST_BYTES = 2 * 1024 * 1024


class RequestSizeLimit:
    """Count streamed POST bytes before FastAPI buffers the body for JSON parsing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_REQUEST_BYTES:
                    raise HTTPException(status_code=413, detail="Request body exceeds the matching API limit.")
            return message

        await self.app(scope, limited_receive, send)


app = FastAPI(title="Gale-Shapley API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,  # type: ignore[arg-type]
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(RequestSizeLimit)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return bounded diagnostics without copying submitted preference maps into responses."""
    detail = [
        {
            "loc": [part[:64] if isinstance(part, str) else part for part in error["loc"]],
            "type": error["type"],
            "msg": error["msg"][:200],
        }
        for error in exc.errors()[:5]
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


# Serve frontend static files
_FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent.parent / "frontend" / "dist"

if _FRONTEND_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIR / "assets"), name="assets")

    @app.get("/")
    def serve_frontend() -> FileResponse:
        """Serve the frontend SPA."""
        return FileResponse(_FRONTEND_DIR / "index.html")
