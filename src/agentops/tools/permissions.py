from __future__ import annotations

from enum import StrEnum


class PermissionClass(StrEnum):
    READ_ONLY = "READ_ONLY"
    MUTATES_WORKSPACE = "MUTATES_WORKSPACE"
    EXTERNAL_WRITE = "EXTERNAL_WRITE"
    SANDBOX_COMMAND = "SANDBOX_COMMAND"
    RETRIEVAL = "RETRIEVAL"
