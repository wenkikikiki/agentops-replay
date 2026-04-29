# Validation Notes

## 2026-04-29

Local public CI-equivalent checks pass after fixing fixture eval commands to use
`python3`, which is the Python executable available in the `sbx` shell template.

Passing commands:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run bandit -q -r src -x tests,.venv,.agentops
git ls-files -z | xargs -0 uv run detect-secrets-hook --baseline .secrets.baseline --
uv run pytest tests/unit tests/integration -m "not sbx and not pgvector" --cov=agentops --cov-report=term-missing --cov-fail-under=85
```

Observed test result:

```text
214 passed, 1 deselected
Total coverage: 85.97%
```

Local sbx acceptance is now partially passing with standalone `sbx` v0.27.0
installed and authenticated.

Passing commands:

```bash
uv run agentops doctor --sbx
uv run agentops sandbox smoke
uv run agentops eval --suite fixture_smoke --retrieval none
uv run agentops replay 780360ee-98e0-4ed3-8433-e479e6d3b28e --retrieval recorded
uv run agentops eval --suite fixture_12 --retrieval none
uv run agentops replay 0422b39b-020c-485a-9aa1-d6f88810e6c0 --retrieval recorded
```

Observed sbx eval results:

```text
Eval fixture_smoke none: 1/1 tasks passed.
Replay recorded succeeded: 0 retrieval events, overlap@k=0.000
Eval fixture_12 none: 12/12 tasks passed.
Replay recorded succeeded: 0 retrieval events, overlap@k=0.000
```

Retrieval-backed acceptance remains blocked locally because no PostgreSQL
database with pgvector is available through `AGENTOPS_PGVECTOR_DSN`.

Failing commands:

```bash
uv run agentops doctor --rag
uv run agentops eval --suite fixture_smoke --retrieval repo+failure
```

Observed failures:

```text
rag doctor failed: AGENTOPS_PGVECTOR_DSN is required
AGENTOPS_PGVECTOR_DSN or --dsn is required for retrieval.
```

The pgvector-marked integration test was attempted and skipped for the same
reason:

```bash
uv run pytest tests/integration -m pgvector
```

```text
SKIPPED [1] tests/integration/test_pgvector_store.py:20: AGENTOPS_PGVECTOR_DSN is required for pgvector integration tests
```

Follow-up: a local Dockerized pgvector database was provisioned on
`127.0.0.1:55432` using `pgvector/pgvector:0.8.2-pg18-trixie`.

Version checks:

```text
server_version: 18.3 (Debian 18.3-1.pgdg13+1)
vector extversion: 0.8.2
```

The first migration attempt exposed a real Alembic configuration bug:
`postgresql://` URLs selected SQLAlchemy's psycopg2 dialect even though the
project depends on psycopg v3. Alembic now normalizes plain PostgreSQL URLs to
`postgresql+psycopg://` internally.

The first live pgvector integration attempt exposed a real search bug:
`PgVectorStore.search` bound filter parameters before vector parameters, causing
Postgres to receive a UUID where the vector placeholder was expected. Search
parameters now follow SQL placeholder order.

Passing commands after those fixes:

```bash
uv run alembic upgrade head
uv run agentops doctor --rag
uv run pytest tests/integration -m pgvector
uv run agentops eval --suite fixture_smoke --retrieval repo+failure
uv run agentops replay e02660a2-cff1-4cdc-8e3b-4c3385c460fc --retrieval recorded
uv run agentops replay e02660a2-cff1-4cdc-8e3b-4c3385c460fc --retrieval recompute
uv run agentops eval --suite fixture_12 --retrieval repo
uv run agentops eval --suite fixture_12 --retrieval repo+failure
uv run agentops eval --suite fixture_12 --retrieval repo+failure+trace
uv run agentops replay 3626575a-c0ec-41b0-8f0f-e40597820dc5 --retrieval recorded
uv run agentops replay 3626575a-c0ec-41b0-8f0f-e40597820dc5 --retrieval recompute
```

Observed retrieval-backed results:

```text
rag doctor passed.
tests/integration/test_pgvector_store.py . [100%]
Eval fixture_smoke repo+failure: 1/1 tasks passed.
Replay recorded succeeded: 2 retrieval events, overlap@k=1.000
Replay recompute succeeded: 2 retrieval events, overlap@k=1.000
Eval fixture_12 repo: 12/12 tasks passed.
Eval fixture_12 repo+failure: 12/12 tasks passed.
Eval fixture_12 repo+failure+trace: 12/12 tasks passed.
Replay recorded succeeded: 4 retrieval events, overlap@k=1.000
Replay recompute succeeded: 4 retrieval events, overlap@k=0.800
```

## 2026-04-28

Public GitHub Actions has not run yet because this branch has not been pushed to
GitHub. The local public CI-equivalent checks pass with CPython 3.12.13.

Self-hosted `sbx` acceptance has not passed yet. The runtime includes
`SbxSandboxBackend`, and unit tests assert exact `sbx` command construction, but
local acceptance cannot run on the current machine because `sbx` is not installed
on `PATH`.

Failing command:

```bash
uv run agentops doctor --sbx
```

Observed failure:

```text
sbx doctor failed: sbx executable was not found on PATH
```

Root cause: the current machine does not provide an installed, authenticated
Docker Sandboxes CLI.

Unblock plan: run `.github/workflows/sbx-acceptance.yml` on a self-hosted
runner with Docker Sandboxes available, then record the passing acceptance
commands before making runtime claims.

PostgreSQL/pgvector integration has not run locally. The repository includes
Alembic schema migration code and pgvector integration tests marked `pgvector`,
but no PostgreSQL server with pgvector is available through
`AGENTOPS_PGVECTOR_DSN`.

Skipped command:

```bash
uv run pytest tests/integration -m pgvector
```

Root cause: the current machine does not provide a PostgreSQL database with the
pgvector extension installed and reachable by a test DSN.

Unblock plan: provision PostgreSQL with pgvector, run `alembic upgrade head`,
set `AGENTOPS_PGVECTOR_DSN`, and run the pgvector-marked integration tests on
the acceptance runner.

The repository includes `.github/workflows/sbx-acceptance.yml` for the
self-hosted lane. It has not run yet for the same local blockers above. The
required acceptance commands are:

```bash
uv run agentops doctor --sbx
uv run alembic upgrade head
uv run agentops doctor --rag
uv run agentops sandbox smoke
uv run agentops eval --suite fixture_smoke --retrieval repo+failure
uv run agentops replay <latest_run_id> --retrieval recorded
```

No fixture benchmark metrics are reported in `README.md` because those commands
have not completed on a runner with Docker Sandboxes and pgvector configured.
