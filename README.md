# agentrun

[![CI](https://github.com/jwin345-spec/agentrun/actions/workflows/ci.yml/badge.svg)](https://github.com/jwin345-spec/agentrun/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

A small service that runs LLM tool-calling agents as **durable, inspectable jobs**.

You `POST` a task. A background worker drives the model ↔ tool loop, persisting every model
call and tool call to the database as it goes. If the worker crashes, another one picks the
run up from the last saved step. Afterwards, you can read back exactly what the model was
sent, what it asked for, what each tool returned, and how long each step took.

Built with Python 3.11+, FastAPI, SQLAlchemy 2 (async), Pydantic 2 and the Anthropic SDK.
SQLite for local work; PostgreSQL in production.

## Why

A single `messages.create` call in a request handler works for a demo. It stops working
once an agent has to call real systems:

- **Model output is untrusted input.** The model can ask for a tool that does not exist,
  or for one that does with arguments that are wrong. Nothing should run until the
  request has been validated.
- **Agent runs are long and fail halfway.** Rate limits, provider overloads, slow tools
  and deploys all land in the middle of a multi-step run. Restarting from scratch repeats
  work, and if a tool has side effects, it repeats those too.
- **"What did the agent do?"** is the first question in every incident. If the answer
  only lived in the process's memory, it is gone.

## How it works

```
POST /runs ──► runs table (queued)
                    │
         worker claims with a lease ◄── heartbeat renews the lease
                    │
   ┌────────────────▼────────────────┐
   │  model call ──► step recorded   │
   │       │                         │
   │  tool_use? ──no──► succeeded    │
   │       │ yes                     │
   │  validate args against schema   │
   │  execute (timeout, retries)     │
   │  step recorded, transcript saved│
   └────────────────┬────────────────┘
                    └── loop until done, step limit, or failure
```

### Tools are explicit and validated

Every tool is registered with a Pydantic input model, a timeout, a retry budget and an
`idempotent` flag:

```python
registry.register(
    Tool(
        name="create_support_ticket",
        description="Open a support ticket for an order.",
        input_model=TicketInput,  # extra="forbid", patterns, length limits
        handler=create_support_ticket,
        timeout_seconds=10,
        idempotent=False,  # has side effects: never re-run blindly
    )
)
```

An unknown tool name or invalid arguments never reach a handler. The error goes back to
the model as a `tool_result` with `is_error: true`, so it can correct itself. A bug inside a
handler is reported the same way, without crashing the run. Tool output is truncated to a
configurable size before it is added to the context.

### State lives in the database, not the process

The run's transcript (in Messages API shape) is saved after every step. A worker that
claims a run continues from that transcript. Nothing is held only in memory.

Workers claim runs with a **lease** (`FOR UPDATE SKIP LOCKED` on PostgreSQL) and renew it
with a heartbeat. Every write a worker makes is **fenced** on lease ownership. If a worker
stalls past its lease and another takes over, the stale worker's writes are rejected and it
abandons the run instead of overwriting the new owner's progress.

### Crashes in the middle of a tool call

The hard case is a tool call that started but never recorded a result. agentrun handles it
based on what the tool declared:

| Previous attempt                  | Idempotent tool           | Side-effecting tool                              |
| --------------------------------- | ------------------------- | ------------------------------------------------ |
| finished, result recorded         | reuse the recorded result | reuse the recorded result                        |
| started, outcome unknown          | run it again              | **don't run**; tell the model the outcome is unknown |

Handlers also get a stable `ctx.idempotency_key` (`run_id:tool_use_id`) to pass to the
system they call, so the downstream service can deduplicate retries too.

### Model failures

The Anthropic adapter maps SDK errors onto two internal types, so provider details stay
out of the engine:

- `TransientModelError` (429, 5xx, overloads, network): the run is re-queued with
  exponential backoff, up to `AGENTRUN_MAX_ATTEMPTS`.
- `PermanentModelError` (400, 401, 403, 404): the run fails with the reason.

A `refusal` stop reason fails the run cleanly. Requests opt into server-side refusal
fallbacks, use adaptive thinking, and send back the model's content blocks unchanged on the
next turn.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...                         # or `ant auth login`
agentrun --port 8000
```

```bash
curl -s localhost:8000/runs -H 'content-type: application/json' \
  -H 'Idempotency-Key: demo-1' \
  -d '{"input": "Where is order A-1001, and what is 19 * 21?"}'
# {"id": "6f0c…", "status": "queued", …}

curl -s localhost:8000/runs/6f0c…          # status, output, token usage, attempts
curl -s localhost:8000/runs/6f0c…/steps    # every model and tool call, with timings
```

Interactive API docs are at `http://localhost:8000/docs`.

## API

| Method | Path                       | Description                                                   |
| ------ | -------------------------- | ------------------------------------------------------------- |
| POST   | `/runs`                    | Queue a run. `Idempotency-Key` header replays the original run; reusing a key with a different `input`, `system` or `max_steps` returns 409. |
| GET    | `/runs/{id}`               | Status, output or error, token usage, attempts.               |
| GET    | `/runs/{id}/steps`         | Ordered model and tool steps with request, response, status and duration. |
| GET    | `/runs/{id}/transcript`    | The full conversation as sent to the model.                   |
| GET    | `/tools`                   | Registered tool definitions.                                  |
| GET    | `/healthz`                 | Liveness.                                                     |

### Idempotency keys

The server stores a SHA-256 fingerprint of the body the client sent with each key. A retry
matches regardless of JSON key order or spacing, and `null` is the same as leaving a field
out. Server defaults are not part of the fingerprint, so changing the configured system
prompt or step limit between a request and its retry does not cause a 409. Sending a field
explicitly where the first request omitted it does count as a different body.

Runs created before fingerprints were stored are still compared by `input` only.

## Configuration

All settings are environment variables. See [.env.example](./.env.example).

| Variable                   | Default                              |
| -------------------------- | ------------------------------------ |
| `AGENTRUN_DATABASE_URL`    | `sqlite+aiosqlite:///./agentrun.db`  |
| `AGENTRUN_MODEL`           | `claude-opus-5-5`                    |
| `AGENTRUN_MODEL_EFFORT`    | `medium`                             |
| `AGENTRUN_MAX_STEPS`       | `12`                                 |
| `AGENTRUN_MAX_ATTEMPTS`    | `3`                                  |
| `AGENTRUN_WORKERS`         | `2`                                  |
| `AGENTRUN_LEASE_SECONDS`   | `30`                                 |

For PostgreSQL: `pip install -e ".[postgres]"` and set
`AGENTRUN_DATABASE_URL=postgresql+asyncpg://user:pass@host/db`.

## Project layout

```
src/agentrun/
  app.py               FastAPI routes and wiring
  engine.py            the agent loop and crash recovery
  worker.py            claim / heartbeat / graceful shutdown
  store.py             fenced data access, lease claiming
  db.py                schema (runs, steps)
  tools/registry.py    tool registration, validation, timeouts, retries
  tools/builtin.py     example tools (calculator, order lookup, support ticket)
  llm/base.py          provider boundary
  llm/anthropic_client.py  Claude adapter
  llm/scripted.py      deterministic model for tests
tests/                 registry, engine, recovery/fencing and API tests
```

## Development

```bash
pytest           # tests use a scripted model and need no API key
ruff check . && ruff format --check .
mypy
```

The recovery tests in `tests/test_recovery.py` leave the database the way a crashed worker
would: a run with an expired lease and a tool step that was started but never finished. A
fresh worker then claims the run, and the tests check what it does.

## Limitations

- No human-in-the-loop approval step yet; side-effecting tools run as soon as they pass
  validation.
- Schema is created at startup (`AGENTRUN_CREATE_SCHEMA=true`). A real deployment would use
  migrations (Alembic).
- Tool calls within one model turn run concurrently; there is no per-tool concurrency limit.

## License

MIT
