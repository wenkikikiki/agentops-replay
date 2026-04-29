from __future__ import annotations

from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentops.runs.records import JsonValue, RetrievalMode


class EvalMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    suite_name: str = Field(default="adhoc", min_length=1)
    task_id: str = Field(min_length=1)
    sandbox_backend: str
    retrieval_mode: RetrievalMode
    passed: bool
    command_count: int = Field(ge=0)
    failed_test_runs: int = Field(ge=0)
    files_touched: int = Field(ge=0)
    patch_bytes: int = Field(ge=0)
    policy_violations: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    retrieval_precision_at_5: float = Field(default=0.0, ge=0.0, le=1.0)
    checkpoint_count: int = Field(default=0, ge=0)
    replay_success: bool = False
    fork_leakage_violations: int = Field(default=0, ge=0)
    metrics: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("sandbox_backend")
    @classmethod
    def sandbox_backend_must_be_sbx(cls, sandbox_backend: str) -> str:
        if sandbox_backend != "sbx":
            msg = "benchmarked eval metrics require sandbox_backend='sbx'"
            raise ValueError(msg)
        return sandbox_backend


class EvalSuiteReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    suite_name: str
    retrieval_mode: RetrievalMode
    run_ids: tuple[UUID, ...]
    metrics: tuple[EvalMetrics, ...]

    @property
    def passed_count(self) -> int:
        return sum(1 for metric in self.metrics if metric.passed)

    @property
    def failed_count(self) -> int:
        return len(self.metrics) - self.passed_count


def write_eval_metrics(path: Path, metrics: EvalMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{metrics.model_dump_json(indent=2)}\n", encoding="utf-8")


def read_eval_metrics(path: Path) -> EvalMetrics:
    return EvalMetrics.model_validate_json(path.read_text(encoding="utf-8"))
