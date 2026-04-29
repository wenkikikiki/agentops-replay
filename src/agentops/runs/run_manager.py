from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from agentops.runs.records import RetrievalMode, RunRecord, SandboxBackendName


class RunAlreadyExistsError(FileExistsError):
    def __init__(self, run_id: UUID, run_dir: Path) -> None:
        super().__init__(f"run already exists for {run_id}: {run_dir}")
        self.run_id = run_id
        self.run_dir = run_dir


class RunManager:
    def __init__(self, runs_root: Path) -> None:
        self.runs_root = runs_root

    def create_run(
        self,
        *,
        task_id: str,
        sandbox_backend: SandboxBackendName,
        retrieval_mode: RetrievalMode,
        run_id: UUID | None = None,
    ) -> RunRecord:
        record = RunRecord(
            run_id=run_id if run_id is not None else uuid4(),
            task_id=task_id,
            sandbox_backend=sandbox_backend,
            retrieval_mode=retrieval_mode,
        )
        self._claim_run_dir(record.run_id)
        self._ensure_run_layout(record.run_id)
        self.write_manifest(record)
        return record

    def run_dir(self, run_id: UUID) -> Path:
        return self.runs_root / str(run_id)

    def manifest_path(self, run_id: UUID) -> Path:
        return self.run_dir(run_id) / "manifest.json"

    def traces_path(self, run_id: UUID) -> Path:
        return self.run_dir(run_id) / "artifacts" / "traces.jsonl"

    def workspace_repo_path(self, run_id: UUID) -> Path:
        return self.run_dir(run_id) / "workspace" / "repo"

    def checkpoints_dir(self, run_id: UUID) -> Path:
        return self.run_dir(run_id) / "checkpoints"

    def artifacts_dir(self, run_id: UUID) -> Path:
        return self.run_dir(run_id) / "artifacts"

    def metrics_path(self, run_id: UUID) -> Path:
        return self.artifacts_dir(run_id) / "metrics.json"

    def final_patch_path(self, run_id: UUID) -> Path:
        return self.artifacts_dir(run_id) / "final.patch"

    def load_manifest(self, run_id: UUID) -> RunRecord:
        return RunRecord.model_validate_json(self.manifest_path(run_id).read_text(encoding="utf-8"))

    def write_manifest(self, record: RunRecord) -> None:
        manifest_path = self.manifest_path(record.run_id)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(f"{record.model_dump_json(indent=2)}\n", encoding="utf-8")

    def _claim_run_dir(self, run_id: UUID) -> None:
        run_dir = self.run_dir(run_id)
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise RunAlreadyExistsError(run_id, run_dir) from exc

    def _ensure_run_layout(self, run_id: UUID) -> None:
        self.workspace_repo_path(run_id).mkdir(parents=True, exist_ok=True)
        self.artifacts_dir(run_id).mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir(run_id).mkdir(parents=True, exist_ok=True)
        self.traces_path(run_id).touch(exist_ok=True)
        self.metrics_path(run_id).write_text("{}\n", encoding="utf-8")
        self.final_patch_path(run_id).touch(exist_ok=True)
