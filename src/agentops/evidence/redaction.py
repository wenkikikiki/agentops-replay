from __future__ import annotations

import fnmatch
import re
from pathlib import Path

DENIED_PATH_PATTERNS = (
    ".env",
    ".env.*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "*.pem",
    "*.key",
    "*.p12",
    "*.crt",
    "*credential*",
    "*secret*",
    "*token*",
    "id_rsa",
    "id_ed25519",
)

DENIED_PATH_PARTS = frozenset({".agentops", ".git", ".venv", "__pycache__", "node_modules"})

# Bandit suppression rationale: this string is a detector regex, not a secret.
SECRET_ASSIGNMENT_NAME_PATTERN = (  # nosec B105
    r"(?:[A-Za-z0-9]+[_-])*"
    r"(?:api[_-]?key|access[_-]?key|access[_-]?token|github[_-]?token|secret[_-]?key|"
    r"client[_-]?secret|aws[_-]?access[_-]?key[_-]?id|"
    r"aws[_-]?secret[_-]?access[_-]?key|private[_-]?key|refresh[_-]?token|"
    r"auth[_-]?token|token|secret|password)"
    r"(?:[_-][A-Za-z0-9]+)*"
)

SECRET_CONTENT_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(
        rf"(?i)[\"']?\b{SECRET_ASSIGNMENT_NAME_PATTERN}\b[\"']?\s*[:=]\s*"
        r"(?:\"[^\n\"]{12,}\"|'[^\n']{12,}'|\S{12,})"
    ),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-proj-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
)


class RedactionError(ValueError):
    pass


class SecretPathError(RedactionError):
    def __init__(self, path: Path) -> None:
        super().__init__(f"path must not be indexed because it may contain secrets: {path}")
        self.path = path


class SecretContentError(RedactionError):
    pass


def ensure_indexable_path(path: Path) -> None:
    normalized_parts = tuple(part.lower() for part in path.parts)
    if any(part in DENIED_PATH_PARTS for part in normalized_parts):
        raise SecretPathError(path)
    if any(
        fnmatch.fnmatch(part, pattern)
        for part in normalized_parts
        for pattern in DENIED_PATH_PATTERNS
    ):
        raise SecretPathError(path)


def ensure_no_secret_content(content: str) -> None:
    if any(pattern.search(content) for pattern in SECRET_CONTENT_PATTERNS):
        msg = "content appears to contain a secret and must not be indexed"
        raise SecretContentError(msg)


def prepare_indexable_text(path: Path, content: str) -> str:
    ensure_indexable_path(path)
    ensure_no_secret_content(content)
    return content
