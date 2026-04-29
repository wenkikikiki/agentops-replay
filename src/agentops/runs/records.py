from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

type RetrievalMode = Literal["none", "repo", "repo+failure", "repo+failure+trace"]
type RunStatus = Literal["running", "passed", "failed", "error"]
type SandboxBackendName = Literal["sbx", "fake"]
type JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def utc_now() -> datetime:
    return datetime.now(UTC)


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: UUID = Field(default_factory=uuid4)
    task_id: str = Field(min_length=1)
    sandbox_backend: SandboxBackendName
    retrieval_mode: RetrievalMode
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    status: RunStatus = "running"


class CheckpointRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    checkpoint_id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    parent_checkpoint_id: UUID | None = None
    checkpoint_seq: int = Field(ge=0)
    git_commit: str = Field(min_length=1)
    empty_directories: tuple[str, ...] = Field(default_factory=tuple)
    created_at: datetime = Field(default_factory=utc_now)


class TraceEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    checkpoint_id: UUID | None = None
    event_seq: int = Field(ge=0)
    event_kind: str = Field(min_length=1)
    payload: dict[str, JsonValue]
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("payload")
    @classmethod
    def payload_must_not_contain_non_finite_floats(
        cls, payload: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        for value in payload.values():
            ensure_finite_json_value(value)
        return payload


def ensure_finite_json_value(value: JsonValue) -> None:
    if isinstance(value, float) and not isfinite(value):
        msg = "trace payload contains a non-finite float"
        raise ValueError(msg)
    if isinstance(value, list):
        for item in value:
            ensure_finite_json_value(item)
    if isinstance(value, dict):
        for item in value.values():
            ensure_finite_json_value(item)
