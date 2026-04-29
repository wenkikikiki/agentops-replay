# AgentOps Replay

AgentOps Replay is an experimental runtime and evaluation harness for
sandboxed repair runs. It executes fixture repairs inside Docker Sandboxes
(`sbx`), records checkpointed workspaces and command traces, indexes evidence
into pgvector, and can replay recorded retrieval events from a run.

The project is still pre-release. The standard public test lane covers static
checks, unit tests, and non-`sbx` integration tests. Full runtime and benchmark
claims require a host with Docker Sandboxes plus a PostgreSQL/pgvector database;
no benchmark numbers are published until that acceptance lane passes.

## What It Does

- Creates isolated per-run workspaces backed by Docker Sandboxes.
- Records run manifests, checkpoint metadata, command traces, diffs, and final
  patches under `.agentops/`.
- Indexes repository, failure, command, diff, and patch-case evidence into a
  pgvector store.
- Supports recorded and recomputed replay of retrieval results for completed
  runs.
- Includes deterministic fixture evals for validating the runtime plumbing.

## Requirements

- Python 3.12.
- [`uv`](https://docs.astral.sh/uv/) for dependency management.
- Docker Sandboxes (`sbx`) for real runtime/eval execution.
- PostgreSQL with pgvector for retrieval modes other than `none`.
- `AGENTOPS_PGVECTOR_DSN` or `--dsn` when using pgvector-backed retrieval.

## Quick Start

From a checkout:

```bash
uv sync --locked
uv run agentops --help
uv run pytest tests/unit tests/integration -m "not sbx and not pgvector"
```

The Python distribution is named `agentops-replay`. It installs the `agentops`
command and the `agentops` Python package.

## Runtime Validation

Use the doctor commands before making runtime claims from a machine:

```bash
uv run agentops doctor --sbx
uv run alembic upgrade head
uv run agentops doctor --rag
uv run agentops sandbox smoke
```

`doctor --sbx` checks that Docker Sandboxes is installed, authenticated, and able
to create and remove a sandbox. `doctor --rag` checks that the local embedding
stack can import and that the configured PostgreSQL/pgvector database is
reachable. `alembic upgrade head` applies the evidence-store schema expected by
pgvector-backed retrieval.

For a local Dockerized pgvector database:

```bash
printf "Local pgvector password: "
IFS= read -r AGENTOPS_PGVECTOR_PASSWORD
docker run --name agentops-pgvector \
  -p 127.0.0.1:55432:5432 \
  -e POSTGRES_USER=agentops \
  -e POSTGRES_PASSWORD="$AGENTOPS_PGVECTOR_PASSWORD" \
  -e POSTGRES_DB=agentops_replay \
  -d pgvector/pgvector:0.8.2-pg18-trixie

export AGENTOPS_PGVECTOR_DSN="$(AGENTOPS_PGVECTOR_PASSWORD="$AGENTOPS_PGVECTOR_PASSWORD" python3 -c '
from urllib.parse import quote
import os

password = quote(os.environ["AGENTOPS_PGVECTOR_PASSWORD"], safe="")
print(f"postgresql://agentops:{password}@127.0.0.1:55432/agentops_replay")
')"
unset AGENTOPS_PGVECTOR_PASSWORD
docker exec agentops-pgvector psql -U agentops -d agentops_replay -c 'CREATE EXTENSION IF NOT EXISTS vector;'
uv run alembic upgrade head
uv run agentops doctor --rag
```

## Eval And Replay

Fixture evals are wired through the same run, checkpoint, trace, and evidence
paths used by the runtime. They require Docker Sandboxes. Retrieval modes other
than `none` also require `AGENTOPS_PGVECTOR_DSN` or `--dsn`.

After `doctor --sbx`, `alembic upgrade head`, and `doctor --rag` pass, run:

```bash
uv run agentops eval --suite fixture_smoke --retrieval repo+failure
uv run agentops replay <run_id> --retrieval recorded
uv run agentops replay <run_id> --retrieval recompute
```

After `doctor --sbx` passes, a sandboxed eval without pgvector can use
`--retrieval none`:

```bash
uv run agentops eval --suite fixture_smoke --retrieval none
```

Benchmark metrics are written only for `sandbox_backend="sbx"`. The table below
tracks which public fixture runs have completed locally.

| Suite | Retrieval | Status |
| --- | --- | --- |
| `fixture_smoke` | `none` | Passed locally: 1/1 on sbx |
| `fixture_12` | `none` | Passed locally: 12/12 on sbx |
| `fixture_smoke` | `repo+failure` | Passed locally: 1/1 on sbx + pgvector |
| `fixture_12` | `repo`, `repo+failure`, `repo+failure+trace` | Passed locally: 12/12 for each mode on sbx + pgvector |

## License

AgentOps Replay is distributed under the MIT License. See `LICENSE`.
