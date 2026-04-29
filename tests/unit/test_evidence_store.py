from __future__ import annotations

from math import inf, nan
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from agentops.evidence.embeddings import FakeEmbeddingProvider
from agentops.evidence.pgvector_store import PgVectorStore
from agentops.evidence.redaction import (
    SecretContentError,
    SecretPathError,
    ensure_indexable_path,
    ensure_no_secret_content,
    prepare_indexable_text,
)
from agentops.evidence.vector_store import EMBEDDING_DIMENSION, EvidenceChunk, FakeVectorStore


def embedding_with_axis(axis: int) -> tuple[float, ...]:
    values = [0.0] * EMBEDDING_DIMENSION
    values[axis] = 1.0
    return tuple(values)


def make_chunk(*, content: str, axis: int, checkpoint_id: UUID | None = None) -> EvidenceChunk:
    return EvidenceChunk(
        run_id=uuid4(),
        checkpoint_id=checkpoint_id,
        source_kind="repo_code",
        source_uri=f"repo://{content}",
        content_hash=f"hash-{content}",
        content=content,
        metadata={"path": f"{content}.py"},
        embedding=embedding_with_axis(axis),
        embedding_model="fake",
    )


def test_fake_embedding_provider_is_deterministic_and_384_dimensional() -> None:
    provider = FakeEmbeddingProvider()

    first = provider.embed_texts(["same text"])[0]
    second = provider.embed_texts(["same text"])[0]

    assert first == second
    assert len(first) == EMBEDDING_DIMENSION


def test_fake_vector_store_returns_nearest_chunk_by_cosine_score() -> None:
    store = FakeVectorStore()
    near = make_chunk(content="near", axis=0)
    far = make_chunk(content="far", axis=1)
    store.insert_chunk(far)
    store.insert_chunk(near)

    results = store.search(query_embedding=embedding_with_axis(0), k=2)

    assert [result.chunk.content for result in results] == ["near", "far"]
    assert results[0].rank == 1
    assert results[0].score > results[1].score


def test_fake_vector_store_filters_by_run_checkpoint_and_source_kind() -> None:
    run_id = uuid4()
    checkpoint_id = uuid4()
    included = EvidenceChunk(
        run_id=run_id,
        checkpoint_id=checkpoint_id,
        source_kind="repo_test",
        source_uri="repo://tests/test_calc.py",
        content_hash="hash-included",
        content="def test_calc(): pass",
        metadata={"path": "tests/test_calc.py"},
        embedding=embedding_with_axis(0),
        embedding_model="fake",
    )
    excluded = EvidenceChunk(
        run_id=run_id,
        checkpoint_id=uuid4(),
        source_kind="repo_code",
        source_uri="repo://src/calc.py",
        content_hash="hash-excluded",
        content="def calc(): pass",
        metadata={"path": "src/calc.py"},
        embedding=embedding_with_axis(0),
        embedding_model="fake",
    )
    store = FakeVectorStore()
    store.insert_chunk(included)
    store.insert_chunk(excluded)

    results = store.search(
        query_embedding=embedding_with_axis(0),
        k=5,
        run_id=run_id,
        checkpoint_ids={checkpoint_id},
        source_kinds={"repo_test"},
    )

    assert [result.chunk.chunk_id for result in results] == [included.chunk_id]


def test_evidence_chunk_rejects_wrong_embedding_dimension() -> None:
    with pytest.raises(ValueError, match="384 dimensions"):
        EvidenceChunk(
            source_kind="repo_code",
            source_uri="repo://src/calc.py",
            content_hash="hash",
            content="content",
            metadata={},
            embedding=(1.0,),
            embedding_model="fake",
        )


@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
def test_evidence_chunk_rejects_non_finite_embeddings(bad_value: float) -> None:
    embedding = list(embedding_with_axis(0))
    embedding[0] = bad_value

    with pytest.raises(ValueError, match="finite"):
        EvidenceChunk(
            source_kind="repo_code",
            source_uri="repo://src/calc.py",
            content_hash="hash",
            content="content",
            metadata={},
            embedding=tuple(embedding),
            embedding_model="fake",
        )


@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
def test_pgvector_store_rejects_non_finite_query_embeddings(bad_value: float) -> None:
    embedding = list(embedding_with_axis(0))
    embedding[0] = bad_value

    with pytest.raises(ValueError, match="finite"):
        PgVectorStore("postgresql://example.invalid/db").search(
            query_embedding=tuple(embedding),
            k=1,
        )


@pytest.mark.parametrize(
    "path",
    [
        Path(".env"),
        Path(".env.local"),
        Path("secret.pem"),
        Path("token.txt"),
        Path(".npmrc"),
        Path("secrets.json"),
        Path("github_token"),
        Path("src/secrets/config.json"),
        Path("src/credentials/config.json"),
        Path("src/tokens/config.json"),
        Path("id_rsa"),
        Path(".git/config"),
        Path(".agentops/runs/manifest.json"),
        Path("node_modules/pkg/index.js"),
    ],
)
def test_redaction_refuses_secret_paths(path: Path) -> None:
    with pytest.raises(SecretPathError):
        ensure_indexable_path(path)


def synthetic_private_key_marker() -> str:
    return "-----BEGIN " + "PRIVATE KEY-----\nabc\n-----END " + "PRIVATE KEY-----"


@pytest.mark.parametrize(
    "content",
    [
        synthetic_private_key_marker(),
        "api_key = '" + ("a" * 24) + "'",
        '"token": "' + ("a" * 24) + '"',
        "github_token: " + ("a" * 24),
        "token=" + ("a" * 24),
        "SECRET_KEY=" + ("a" * 24),
        "DJANGO_SECRET_KEY=" + ("a" * 24),
        "client_secret=" + ("a" * 24),
        "AWS_ACCESS_KEY_ID=" + ("A" * 20),
        'PASSWORD="' + ("p@ss!" * 3) + '"',
        'SECRET_KEY="' + "abc!def?ghi#jkl" + '"',
        'DATABASE_PASSWORD="' + "abc def ghi jkl mno" + '"',
        "ghp_" + ("A" * 24),
        "github_pat_" + ("A" * 24),
        "sk-proj-" + ("A" * 24),
    ],
)
def test_redaction_refuses_secret_content(content: str) -> None:
    with pytest.raises(SecretContentError):
        ensure_no_secret_content(content)


@pytest.mark.parametrize(
    "content",
    [
        "secretary = '" + ("a" * 24) + "'",
        "tokenized_label = '" + ("a" * 24) + "'",
    ],
)
def test_redaction_allows_non_secret_assignment_names(content: str) -> None:
    ensure_no_secret_content(content)


def test_prepare_indexable_text_returns_safe_content() -> None:
    assert prepare_indexable_text(Path("src/calc.py"), "def add(a, b): return a + b\n").startswith(
        "def add"
    )


def test_alembic_migration_contains_pgvector_schema() -> None:
    migration = Path("alembic/versions/0001_evidence_schema.py").read_text(encoding="utf-8")

    assert "CREATE EXTENSION IF NOT EXISTS vector" in migration
    assert "embedding vector(384) NOT NULL" in migration
    assert "USING hnsw (embedding vector_cosine_ops)" in migration


def test_alembic_env_reads_pgvector_dsn() -> None:
    env_source = Path("alembic/env.py").read_text(encoding="utf-8")

    assert "AGENTOPS_PGVECTOR_DSN" in env_source
    assert "set sqlalchemy.url or AGENTOPS_PGVECTOR_DSN" in env_source
    assert "postgresql+psycopg://" in env_source
