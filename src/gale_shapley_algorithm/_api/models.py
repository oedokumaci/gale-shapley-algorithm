"""Pydantic request/response models for the API."""

from typing import Annotated, Self

from pydantic import BaseModel, BeforeValidator, Field, model_validator

MAX_PEOPLE_PER_SIDE = 100
MAX_NAME_LENGTH = 64


def _check_collection_size(value: object) -> object:
    """Reject oversized JSON collections before validating individual names."""
    if isinstance(value, (list, dict)) and len(value) > MAX_PEOPLE_PER_SIDE:
        raise ValueError(f"Matching supports at most {MAX_PEOPLE_PER_SIDE} participants per side or preference list")
    return value


ParticipantName = Annotated[str, Field(max_length=MAX_NAME_LENGTH)]
PreferenceList = Annotated[
    list[ParticipantName], Field(max_length=MAX_PEOPLE_PER_SIDE), BeforeValidator(_check_collection_size)
]
PreferenceSide = Annotated[
    dict[ParticipantName, PreferenceList],
    Field(max_length=MAX_PEOPLE_PER_SIDE),
    BeforeValidator(_check_collection_size),
]


class MatchingRequest(BaseModel):
    """Request body for matching endpoints."""

    proposer_preferences: PreferenceSide
    responder_preferences: PreferenceSide

    @model_validator(mode="after")
    def _validate_preferences(self) -> Self:
        for preferences, other_side, other_role in (
            (self.proposer_preferences, self.responder_preferences, "responder"),
            (self.responder_preferences, self.proposer_preferences, "proposer"),
        ):
            for name, choices in preferences.items():
                seen: set[str] = set()
                for choice in choices:
                    if choice in seen:
                        raise ValueError(f"{name!r} repeats {choice!r} in their preference list")
                    if choice not in other_side:
                        raise ValueError(f"unknown {other_role} {choice!r} in preferences for {name!r}")
                    seen.add(choice)
        return self


class ProposalAction(BaseModel):
    """A proposer-responder pair representing an action."""

    proposer: str
    responder: str


class MatchingResponse(BaseModel):
    """Response for the matching endpoint, combines MatchingResult and StabilityResult."""

    rounds: int
    matches: dict[str, str]
    unmatched: list[str]
    self_matches: list[str]
    all_matched: bool
    is_stable: bool
    is_individually_rational: bool
    blocking_pairs: list[tuple[str, str]]


class RoundStep(BaseModel):
    """Snapshot of a single round of the algorithm."""

    round: int
    proposals: list[ProposalAction]
    rejections: list[ProposalAction]
    tentative_matches: list[ProposalAction]
    self_matches: list[str]


class StepsResponse(BaseModel):
    """Response for the step-through endpoint."""

    steps: list[RoundStep]
    final_result: MatchingResponse
