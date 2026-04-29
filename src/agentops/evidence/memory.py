from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import UUID

from agentops.evidence.chunking import deterministic_chunk_id
from agentops.evidence.embeddings import EmbeddingProvider
from agentops.evidence.failure_parser import PytestFailure, parse_pytest_failures
from agentops.evidence.redaction import ensure_indexable_path, ensure_no_secret_content
from agentops.evidence.vector_store import EvidenceChunk, EvidenceSourceKind, VectorStore
from agentops.runs.records import CheckpointRecord, JsonValue, RunRecord
from agentops.runtime.command_result import CommandResult

DIFF_SUMMARY_MAX_LINES = 80
DIFF_GIT_PATH_COUNT = 2
DIFF_GIT_RE = re.compile(r"^diff --git (?P<paths>.+)$")
DIFF_RENAME_COPY_PREFIXES = ("rename from ", "rename to ", "copy from ", "copy to ")
COMMAND_OUTPUT_MAX_CHARS = 2000


@dataclass(frozen=True)
class IndexedFailures:
    failures: list[PytestFailure]
    chunks: list[EvidenceChunk]


class CommandEvidenceIndexer:
    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def index_command_result(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        command_event_id: UUID,
        result: CommandResult,
        role: str,
        checkpoint_ancestry: list[CheckpointRecord] | None = None,
    ) -> EvidenceChunk:
        _validate_run_checkpoint(run=run, checkpoint=checkpoint)
        ancestry = _checkpoint_ancestry_or_target(checkpoint, checkpoint_ancestry)
        content = _safe_evidence_content(_command_summary_content(result))
        chunk = _single_chunk(
            run=run,
            checkpoint=checkpoint,
            source_kind="command_summary",
            source_uri=f"command://{command_event_id}",
            content=content,
            metadata={
                "command_event_id": str(command_event_id),
                "checkpoint_id": str(checkpoint.checkpoint_id),
                "role": role,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "command": cast("list[JsonValue]", result.command),
            },
            embedding=self.embedding_provider.embed_texts([content])[0],
            embedding_model=self.embedding_provider.model_name,
        )
        self.vector_store.upsert_scoped_chunks(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=ancestry,
            chunks=[chunk],
        )
        return chunk


class FailureEvidenceIndexer:
    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def index_pytest_output(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        command_event_id: UUID,
        output: str,
        checkpoint_ancestry: list[CheckpointRecord] | None = None,
    ) -> IndexedFailures:
        _validate_run_checkpoint(run=run, checkpoint=checkpoint)
        ancestry = _checkpoint_ancestry_or_target(checkpoint, checkpoint_ancestry)
        failures = parse_pytest_failures(
            output,
            command_event_id=command_event_id,
            checkpoint_id=checkpoint.checkpoint_id,
        )
        chunks = self._chunks_for_failures(
            run=run,
            checkpoint=checkpoint,
            failures=failures,
        )
        self.vector_store.upsert_scoped_chunks(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=ancestry,
            chunks=chunks,
        )
        return IndexedFailures(failures=failures, chunks=chunks)

    def _chunks_for_failures(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        failures: list[PytestFailure],
    ) -> list[EvidenceChunk]:
        if not failures:
            return []
        contents = [_safe_evidence_content(failure.content()) for failure in failures]
        embeddings = self.embedding_provider.embed_texts(contents)
        return [
            EvidenceChunk(
                chunk_id=_evidence_chunk_id(
                    source_uri=_failure_source_uri(failure),
                    checkpoint_id=checkpoint.checkpoint_id,
                    content=content,
                ),
                run_id=run.run_id,
                checkpoint_id=checkpoint.checkpoint_id,
                source_kind="test_failure",
                source_uri=_failure_source_uri(failure),
                content_hash=_content_hash(content),
                content=content,
                metadata=failure.metadata(),
                embedding=embedding,
                embedding_model=self.embedding_provider.model_name,
            )
            for failure, content, embedding in zip(failures, contents, embeddings, strict=True)
        ]


class PatchEvidenceIndexer:
    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def index_diff_summary(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        diff_text: str,
        checkpoint_ancestry: list[CheckpointRecord] | None = None,
    ) -> EvidenceChunk:
        _validate_run_checkpoint(run=run, checkpoint=checkpoint)
        ancestry = _checkpoint_ancestry_or_target(checkpoint, checkpoint_ancestry)
        _ensure_diff_paths_safe(diff_text)
        content = _safe_evidence_content(_summarize_diff(diff_text))
        chunk = _single_chunk(
            run=run,
            checkpoint=checkpoint,
            source_kind="diff_summary",
            source_uri=f"diff://{run.run_id}/{checkpoint.checkpoint_id}",
            content=content,
            metadata={"checkpoint_id": str(checkpoint.checkpoint_id)},
            embedding=self.embedding_provider.embed_texts([content])[0],
            embedding_model=self.embedding_provider.model_name,
        )
        self.vector_store.upsert_scoped_chunks(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=ancestry,
            chunks=[chunk],
        )
        return chunk

    def index_patch_case(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        task_id: str,
        failure_signature: str,
        patch_text: str,
        passed: bool,
        visibility: str | None = None,
        checkpoint_ancestry: list[CheckpointRecord] | None = None,
    ) -> EvidenceChunk | None:
        _validate_run_checkpoint(run=run, checkpoint=checkpoint)
        if not passed:
            return None
        if visibility != "shared_benchmark":
            return None
        if run.status != "passed":
            return None
        if run.sandbox_backend != "sbx":
            msg = "shared patch cases require sandbox_backend='sbx'"
            raise ValueError(msg)
        ancestry = _checkpoint_ancestry_or_target(checkpoint, checkpoint_ancestry)
        _ensure_diff_paths_safe(patch_text)
        content = "\n".join(
            [
                f"task: {task_id}",
                f"failure_signature: {failure_signature}",
                "patch:",
                patch_text,
            ]
        )
        content = _safe_evidence_content(content)
        chunk = _single_chunk(
            run=run,
            checkpoint=checkpoint,
            source_kind="patch_case",
            source_uri=f"patch-case://{task_id}/{failure_signature}",
            content=content,
            metadata={
                "task_id": task_id,
                "failure_signature": failure_signature,
                "visibility": visibility,
                "checkpoint_id": str(checkpoint.checkpoint_id),
            },
            embedding=self.embedding_provider.embed_texts([content])[0],
            embedding_model=self.embedding_provider.model_name,
        )
        self.vector_store.upsert_scoped_chunks(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=ancestry,
            chunks=[chunk],
        )
        return chunk


def _single_chunk(
    *,
    run: RunRecord,
    checkpoint: CheckpointRecord,
    source_kind: EvidenceSourceKind,
    source_uri: str,
    content: str,
    metadata: dict[str, JsonValue],
    embedding: tuple[float, ...],
    embedding_model: str,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=_evidence_chunk_id(
            source_uri=source_uri,
            checkpoint_id=checkpoint.checkpoint_id,
            content=content,
        ),
        run_id=run.run_id,
        checkpoint_id=checkpoint.checkpoint_id,
        source_kind=source_kind,
        source_uri=source_uri,
        content_hash=_content_hash(content),
        content=content,
        metadata=metadata,
        embedding=embedding,
        embedding_model=embedding_model,
    )


def _evidence_chunk_id(*, source_uri: str, checkpoint_id: UUID, content: str) -> UUID:
    return deterministic_chunk_id(
        source_uri=source_uri,
        checkpoint_id=checkpoint_id,
        content_hash=_content_hash(content),
    )


def _failure_source_uri(failure: PytestFailure) -> str:
    return f"pytest://{failure.command_event_id}/{failure.failure_signature}"


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _summarize_diff(diff_text: str) -> str:
    lines = diff_text.splitlines()
    if len(lines) <= DIFF_SUMMARY_MAX_LINES:
        return diff_text
    return "\n".join(lines[:DIFF_SUMMARY_MAX_LINES])


def _command_summary_content(result: CommandResult) -> str:
    return "\n".join(
        [
            f"command: {shlex.join(result.command)}",
            f"cwd: {result.cwd}",
            f"exit_code: {result.exit_code}",
            f"timed_out: {result.timed_out}",
            f"stdout: {_truncate_command_output(result.stdout)}",
            f"stderr: {_truncate_command_output(result.stderr)}",
        ]
    )


def _truncate_command_output(output: str) -> str:
    if len(output) <= COMMAND_OUTPUT_MAX_CHARS:
        return output
    return output[:COMMAND_OUTPUT_MAX_CHARS]


def _safe_evidence_content(content: str) -> str:
    ensure_no_secret_content(content)
    return content


def _ensure_diff_paths_safe(diff_text: str) -> None:
    for raw_path in _iter_diff_paths(diff_text):
        normalized_path = _normalize_diff_path(raw_path)
        if normalized_path is None:
            continue
        ensure_indexable_path(Path(normalized_path))


def _iter_diff_paths(diff_text: str) -> list[str]:
    paths: list[str] = []
    for line in diff_text.splitlines():
        if match := DIFF_GIT_RE.match(line):
            paths.extend(_split_diff_git_paths(match.group("paths")))
        elif line.startswith("--- ") or line.startswith("+++ "):
            paths.append(_parse_unified_diff_path(line[4:]))
        else:
            for prefix in DIFF_RENAME_COPY_PREFIXES:
                if line.startswith(prefix):
                    paths.append(line.removeprefix(prefix))
                    break
    return paths


def _split_diff_git_paths(raw_paths: str) -> list[str]:
    try:
        paths = shlex.split(raw_paths)
    except ValueError:
        return [raw_paths]
    if len(paths) >= DIFF_GIT_PATH_COUNT:
        return paths[:DIFF_GIT_PATH_COUNT]
    return paths


def _parse_unified_diff_path(raw_path: str) -> str:
    stripped = raw_path.strip()
    if stripped.startswith('"'):
        try:
            parsed = shlex.split(stripped)
        except ValueError:
            return stripped
        return parsed[0] if parsed else stripped
    return stripped.split("\t", 1)[0].strip()


def _normalize_diff_path(raw_path: str) -> str | None:
    path = _unquote_diff_path(raw_path.strip())
    if not path:
        return None
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def _unquote_diff_path(raw_path: str) -> str:
    if not raw_path.startswith('"'):
        return raw_path
    try:
        parsed = shlex.split(raw_path)
    except ValueError:
        return raw_path.strip('"')
    return parsed[0] if parsed else raw_path


def _checkpoint_ancestry_or_target(
    checkpoint: CheckpointRecord,
    checkpoint_ancestry: list[CheckpointRecord] | None,
) -> list[CheckpointRecord]:
    if checkpoint_ancestry is None:
        if checkpoint.parent_checkpoint_id is not None:
            msg = "checkpoint_ancestry is required for checkpoints with parents"
            raise ValueError(msg)
        return [checkpoint]
    if checkpoint.parent_checkpoint_id is not None and checkpoint.parent_checkpoint_id not in {
        record.checkpoint_id for record in checkpoint_ancestry
    }:
        msg = "checkpoint_ancestry must include parent checkpoints"
        raise ValueError(msg)
    return checkpoint_ancestry


def _validate_run_checkpoint(*, run: RunRecord, checkpoint: CheckpointRecord) -> None:
    if checkpoint.run_id != run.run_id:
        msg = "checkpoint run_id must match run"
        raise ValueError(msg)
