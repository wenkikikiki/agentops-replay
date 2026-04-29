from __future__ import annotations

from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CommandResult(BaseModel):
    """Serializable result for one sandbox command execution."""

    model_config = ConfigDict(frozen=True)

    command: list[str] = Field(min_length=1)
    cwd: str
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: int = Field(ge=0)
    timeout_seconds: int = Field(gt=0)
    checkpoint_id: UUID | None = None
    timed_out: bool = False

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, raw: str) -> Self:
        return cls.model_validate_json(raw)
