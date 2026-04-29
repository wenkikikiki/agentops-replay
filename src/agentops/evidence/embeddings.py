from __future__ import annotations

import hashlib
import importlib
from collections.abc import Callable, Iterable
from typing import Any, Protocol, cast

from agentops.evidence.vector_store import EMBEDDING_DIMENSION

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingProvider(Protocol):
    model_name: str
    dimension: int

    def embed_texts(self, texts: list[str]) -> list[tuple[float, ...]]: ...


class LocalEmbeddingProviderUnavailableError(RuntimeError):
    pass


class FakeEmbeddingProvider:
    model_name = "fake-embedding-provider"
    dimension = EMBEDDING_DIMENSION

    def embed_texts(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [_fake_embedding(text) for text in texts]


class LocalEmbeddingProvider:
    model_name = DEFAULT_EMBEDDING_MODEL
    dimension = EMBEDDING_DIMENSION

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        try:
            module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise LocalEmbeddingProviderUnavailableError(
                "sentence-transformers is required for LocalEmbeddingProvider"
            ) from exc
        sentence_transformer = cast(Callable[[str], Any], module.__dict__["SentenceTransformer"])
        self._model = sentence_transformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[tuple[float, ...]]:
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        rows = cast(Iterable[Iterable[float]], embeddings)
        return [tuple(float(value) for value in row) for row in rows]


def _fake_embedding(text: str) -> tuple[float, ...]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = []
    for index in range(EMBEDDING_DIMENSION):
        byte = digest[index % len(digest)]
        values.append((byte / 255.0) - 0.5)
    return tuple(values)
