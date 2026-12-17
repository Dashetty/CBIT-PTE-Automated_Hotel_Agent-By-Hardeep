# Hotel Operations Agent

By **Hardeep Dilip Shetty**

An automated operations agent for running a 20-room hotel over the Azzurro Hotels REST API (`hotel-run`), paired with a live operator CLI (`hotel-ctl`) for handling unexpected mid-day events without restarting.

In the 30-minute final run, this system scored **97 / 100**:
- **Rooms for guests:** 30 / 30
- **Guest requests:** 15 / 15
- **Cleaning:** 10 / 10
- **The notice:** 25 / 25
- **Messages & repairs:** 17.2 / 20

## How It Works

The agent splits **language understanding** (LLM structured outputs) from **operational invariants** (deterministic Python rules):

- **`client.py`** — Async `httpx` API client with a sliding-window rate limiter (≤ 3.5 req/s to stay safely under the 5 req/s cap), exponential backoff retries on `429`/`5xx`/network drops, full `/bookings` pagination, clean shutdown on `410 Gone`, and JSONL logging of every request and response.
- **`state.py`** — Event-driven state machine seeded from `/rooms` and `/bookings`, updated continuously via `/events?after=...`. Handles duplicate/replayed events, out-of-order cancellations, departed-guest expiry, and timed room/floor blocks.
- **`nlp.py`** — Uses Pydantic structured outputs (Gemini Flash Lite or OpenAI) with a deterministic offline fallback to parse booking comments, classify and reply to multilingual guest messages, and turn plain-English mid-day notices into executable action plans. Guardrails block refund promises (manager-only policy), resist prompt-injection messages, and enforce `escalate=true` strictly for `refund` or `safety`.
- **`scheduler.py`** — Constraint-checking room allocator (never downgrades, keeps `step_free` guests on Floor 1, protects Floor 1 rooms ahead of time for upcoming `step_free` arrivals, and waits briefly instead of assigning a preference-violating room), SLA-driven cleaning queue (max 2 cleaners, never cleans occupied rooms, still cleans evacuated inspection rooms), and safety-first repair queue (max 1 repair).
- **`dashboard.py` & `control.py`** — Live `Rich` 4×5 room grid and `hotel-ctl` command channel (`block-floor`, `evacuate-room`, `move`, `clean`, `repair`, etc.) for live human overrides during a run.

## Quick Start

1. **Install dependencies** (requires Python 3.13 and `uv`):
   ```bash
   uv sync --python 3.13
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Set `HOTEL_API_KEY` in `.env`, plus either `GEMINI_API_KEY` (with `LLM_PROVIDER=gemini`) or `OPENAI_API_KEY`.

3. **Run the hotel agent**:
   ```bash
   uv run hotel-run
   ```
   Pass `--no-ui` for plain stdout logs.

4. **Send live operator commands** (in a second terminal while `hotel-run` is active):
   ```bash
   uv run hotel-ctl --help
   uv run hotel-ctl evacuate-floor 4 --reason "Fire door stuck"
   uv run hotel-ctl move B7479 205
   ```

5. **Run unit tests**:
   ```bash
   uv run pytest -v
   ```

## Project Layout

```text
src/hotel_agent/
  __init__.py
  client.py      # Rate-limited API client, retries, pagination, JSONL logging
  config.py      # Environment configuration (.env)
  control.py     # Live operator CLI (hotel-ctl) and command queue reader
  dashboard.py   # Rich 4x5 room status grid and event/action panels
  engine.py      # Async main loop coordinating polling, NLP, and schedulers
  main.py        # CLI entrypoint (hotel-run)
  models.py      # Pydantic data models for rooms, bookings, messages, notices
  nlp.py         # LLM structured parsers + deterministic guardrails & fallback
  scheduler.py   # Room scoring/allocation, cleaning queue, repair queue
  state.py       # Real-time hotel state machine and event replay
  time_utils.py  # 12h/24h hotel time parsing and formatting
tests/
  test_core.py   # Unit and regression tests built from practice run logs
```
