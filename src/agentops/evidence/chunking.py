from __future__ import annotations

import ast
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from agentops.evidence.redaction import RedactionError, prepare_indexable_text
from agentops.evidence.vector_store import EvidenceSourceKind
from agentops.runs.records import JsonValue

AGENTOPS_CHUNK_NAMESPACE = uuid5(NAMESPACE_URL, "agentops-replay")
ALLOWED_SUFFIXES = frozenset({".py", ".md", ".toml", ".yaml", ".yml", ".json", ".txt"})
ALLOWED_FILENAMES = frozenset({"Makefile", "requirements.txt", "pyproject.toml", "package.json"})
MAX_FILE_BYTES = 256 * 1024
MAX_CHUNK_CHARS = 3_000
LINE_WINDOW_SIZE = 80
LINE_WINDOW_OVERLAP = 20


@dataclass(frozen=True)
class SourceChunk:
    chunk_id: UUID
    source_kind: EvidenceSourceKind
    source_uri: str
    content_hash: str
    content: str
    metadata: dict[str, JsonValue]


def iter_repo_source_chunks(repo_path: Path, checkpoint_id: UUID) -> list[SourceChunk]:
    chunks: list[SourceChunk] = []
    for file_path in _iter_indexable_files(repo_path):
        relative_path = file_path.relative_to(repo_path)
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            safe_content = prepare_indexable_text(relative_path, content)
        except RedactionError:
            continue
        chunks.extend(chunk_file(relative_path, safe_content, checkpoint_id))
    return chunks


def chunk_file(relative_path: Path, content: str, checkpoint_id: UUID) -> list[SourceChunk]:
    if relative_path.suffix == ".py":
        return _chunk_python_file(relative_path, content, checkpoint_id)
    return _chunk_line_windows(relative_path, content, checkpoint_id)


def deterministic_chunk_id(*, source_uri: str, checkpoint_id: UUID, content_hash: str) -> UUID:
    return uuid5(
        AGENTOPS_CHUNK_NAMESPACE,
        f"{source_uri}|{checkpoint_id}|{content_hash}",
    )


def is_indexable_repo_file(relative_path: Path) -> bool:
    return relative_path.name in ALLOWED_FILENAMES or relative_path.suffix in ALLOWED_SUFFIXES


def _iter_indexable_files(repo_path: Path) -> list[Path]:
    files: list[Path] = []
    for root, dirnames, filenames in os.walk(repo_path):
        root_path = Path(root)
        relative_root = root_path.relative_to(repo_path)
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if _is_safe_index_path(relative_root / dirname)
            and not (root_path / dirname).is_symlink()
        ]
        for filename in filenames:
            file_path = root_path / filename
            if file_path.is_symlink() or file_path.stat().st_size > MAX_FILE_BYTES:
                continue
            relative_path = file_path.relative_to(repo_path)
            if is_indexable_repo_file(relative_path) and _is_safe_index_path(relative_path):
                files.append(file_path)
    return sorted(files)


def _is_safe_index_path(relative_path: Path) -> bool:
    try:
        prepare_indexable_text(relative_path, "")
    except RedactionError:
        return False
    return True


def _chunk_python_file(relative_path: Path, content: str, checkpoint_id: UUID) -> list[SourceChunk]:
    try:
        module = ast.parse(content)
    except SyntaxError:
        return _chunk_line_windows(relative_path, content, checkpoint_id)
    lines = content.splitlines(keepends=True)
    chunks: list[SourceChunk] = []
    pending_module_start: int | None = None
    pending_module_end: int | None = None
    for statement in module.body:
        if _is_symbol_statement(statement):
            if pending_module_start is not None and pending_module_end is not None:
                chunks.extend(
                    _chunks_from_span(
                        relative_path=relative_path,
                        lines=lines,
                        start_line=pending_module_start,
                        end_line=pending_module_end,
                        checkpoint_id=checkpoint_id,
                        metadata={"symbol": "<module>", "symbol_kind": "module"},
                    )
                )
                pending_module_start = None
                pending_module_end = None
            start_line = _statement_start_line(statement)
            end_line = _statement_end_line(statement)
            chunks.extend(
                _chunks_from_span(
                    relative_path=relative_path,
                    lines=lines,
                    start_line=start_line,
                    end_line=end_line,
                    checkpoint_id=checkpoint_id,
                    metadata={
                        "symbol": _statement_name(statement),
                        "symbol_kind": _statement_kind(statement),
                    },
                )
            )
            continue
        statement_start = _statement_start_line(statement)
        statement_end = _statement_end_line(statement)
        if pending_module_start is None:
            pending_module_start = statement_start
        pending_module_end = statement_end
    if pending_module_start is not None and pending_module_end is not None:
        chunks.extend(
            _chunks_from_span(
                relative_path=relative_path,
                lines=lines,
                start_line=pending_module_start,
                end_line=pending_module_end,
                checkpoint_id=checkpoint_id,
                metadata={"symbol": "<module>", "symbol_kind": "module"},
            )
        )
    if not chunks and content.strip():
        chunks.extend(
            _chunks_from_span(
                relative_path=relative_path,
                lines=lines,
                start_line=1,
                end_line=max(len(lines), 1),
                checkpoint_id=checkpoint_id,
                metadata={"symbol": "<module>", "symbol_kind": "module"},
            )
        )
    return chunks


def _chunk_line_windows(
    relative_path: Path, content: str, checkpoint_id: UUID
) -> list[SourceChunk]:
    lines = content.splitlines(keepends=True)
    if not lines and content:
        lines = [content]
    chunks: list[SourceChunk] = []
    step = LINE_WINDOW_SIZE - LINE_WINDOW_OVERLAP
    for start_index in range(0, len(lines), step):
        end_index = min(start_index + LINE_WINDOW_SIZE, len(lines))
        if start_index >= end_index:
            break
        chunks.extend(
            _chunks_from_span(
                relative_path=relative_path,
                lines=lines,
                start_line=start_index + 1,
                end_line=end_index,
                checkpoint_id=checkpoint_id,
                metadata={"chunker": "line_window"},
            )
        )
        if end_index == len(lines):
            break
    return chunks


def _chunks_from_span(
    *,
    relative_path: Path,
    lines: list[str],
    start_line: int,
    end_line: int,
    checkpoint_id: UUID,
    metadata: dict[str, JsonValue],
) -> list[SourceChunk]:
    content = "".join(lines[start_line - 1 : end_line])
    if not content.strip():
        return []
    parts = _split_oversized_content(content)
    chunks: list[SourceChunk] = []
    for part_index, part in enumerate(parts):
        part_metadata: dict[str, JsonValue] = {
            "path": relative_path.as_posix(),
            "line_start": start_line,
            "line_end": end_line,
            **metadata,
        }
        source_uri = f"repo://{relative_path.as_posix()}#L{start_line}-L{end_line}"
        if len(parts) > 1:
            source_uri = f"{source_uri}:part{part_index}"
            part_metadata["chunk_part"] = part_index
        chunks.append(
            _source_chunk(
                relative_path=relative_path,
                source_uri=source_uri,
                content=part,
                checkpoint_id=checkpoint_id,
                metadata=part_metadata,
            )
        )
    return chunks


def _source_chunk(
    *,
    relative_path: Path,
    source_uri: str,
    content: str,
    checkpoint_id: UUID,
    metadata: dict[str, JsonValue],
) -> SourceChunk:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return SourceChunk(
        chunk_id=deterministic_chunk_id(
            source_uri=source_uri,
            checkpoint_id=checkpoint_id,
            content_hash=content_hash,
        ),
        source_kind=_source_kind_for_path(relative_path),
        source_uri=source_uri,
        content_hash=content_hash,
        content=content,
        metadata=metadata,
    )


def _split_oversized_content(content: str) -> list[str]:
    if len(content) <= MAX_CHUNK_CHARS:
        return [content]
    return [
        content[start : start + MAX_CHUNK_CHARS]
        for start in range(0, len(content), MAX_CHUNK_CHARS)
    ]


def _source_kind_for_path(relative_path: Path) -> EvidenceSourceKind:
    parts = relative_path.parts
    if "tests" in parts or relative_path.name.startswith("test_"):
        return "repo_test"
    return "repo_code"


def _is_symbol_statement(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)


def _statement_name(statement: ast.stmt) -> str:
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return statement.name
    return "<module>"


def _statement_kind(statement: ast.stmt) -> str:
    if isinstance(statement, ast.ClassDef):
        return "class"
    if isinstance(statement, ast.AsyncFunctionDef):
        return "async_function"
    if isinstance(statement, ast.FunctionDef):
        return "function"
    return "module"


def _statement_start_line(statement: ast.stmt) -> int:
    decorator_lines: list[int] = []
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        decorator_lines = [decorator.lineno for decorator in statement.decorator_list]
    return min([statement.lineno, *decorator_lines])


def _statement_end_line(statement: ast.stmt) -> int:
    return statement.end_lineno if statement.end_lineno is not None else statement.lineno
