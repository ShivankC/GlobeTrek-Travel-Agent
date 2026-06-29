# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the app

```bash
source .venv/bin/activate
streamlit run app.py
```

To set up from scratch:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Environment variables

Copy `.env.example` to `.env` and fill in:

| Variable | Required | Notes |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Powers the chat backend |
| `OPENAI_MODEL` | No | Defaults to `gpt-4o-mini` |
| `AVIATIONSTACK_API_KEY` | No | Enables flight search; free tier doesn't support date filtering (handled via client-side fallback) |

> Note: `.env.example` references `AMADEUS_CLIENT_ID`/`AMADEUS_CLIENT_SECRET` — those are stale. The actual flight service uses AviationStack (`AVIATIONSTACK_API_KEY`).

## Architecture

**`app.py`** is the entire application — a single-file Streamlit app with no separate frontend build step.

**Data flow per user message:**
1. User message → `_extract_kv_updates` (lightweight regex pre-fill of `trip_state`)
2. → `_maybe_refresh_weather` / `_maybe_refresh_flights` (sidebar context prefetch, TTL-cached)
3. → `_call_llm` (OpenAI with tool-calling loop, up to 3 rounds)
4. → `_apply_backend_lock` (LLM's `trip_updates` merged into `st.session_state.trip_state`)
5. → `st.rerun()` to re-render

**`st.session_state` keys:**
- `messages`: chat history (`[{"role": "user"|"assistant", "content": "..."}]`)
- `trip_state`: dict of 4 fields (`destination`, `transportation`, `accommodation`, `sightseeing`), each `{"draft": str, "locked": bool}`
- `user_context`: browser timezone, GPS location, weather/flight summaries (with timestamps for TTL)

**Tool-calling in `_call_llm`:**
The LLM can call `search_flights` or `get_weather` tools. The loop runs up to `max_tool_rounds=3` with tools available, then forces a final call with `response_format` (structured JSON schema) and no tools. This two-phase approach avoids conflicts between `tools` and `response_format` on the same call.

**LLM response schema** (enforced via `response_format`):
```json
{"reply": "string", "trip_updates": {"destination": {"value": "string", "locked": bool}, ...}}
```

**`services/` package:**
- `services/weather.py` — Open-Meteo geocoding + 7-day forecast (no API key needed)
- `services/flights.py` — AviationStack (free-tier sidebar fallback) + Flight Fare Search via RapidAPI (priced, future-date results used by LLM tool). Key functions: `search_flights_with_price`, `format_fare_results`, `search_flights`, `format_flight_offers`.
- `services/location.py` — OSM Nominatim reverse geocoding (no API key needed)
- `services/pdf.py` — fpdf2-based PDF generator (`build_itinerary_pdf`). All text must pass through `_s()` (latin-1 sanitizer) before reaching fpdf — Helvetica only supports latin-1 and LLM output routinely contains smart quotes, dashes, and currency symbols.

**Locking semantics:** The LLM decides when a trip field is "confirmed" by the user and sets `locked=true` in its JSON response. Locked + non-empty draft = confirmed (✅). Non-empty draft only = captured but unconfirmed (📝). The sidebar renders this via `_render_status_panel`.

**PDF download button:** Appears in `_render_status_panel` only when all 4 fields are locked. Calls `build_itinerary_pdf(trip_state, user_context, messages)`.

## Environment variables (full list)

| Variable | Required | Notes |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Powers the chat backend |
| `OPENAI_MODEL` | No | Defaults to `gpt-4o-mini` |
| `AVIATIONSTACK_API_KEY` | No | Free-tier real-time flights, no date filtering; used as LLM tool fallback |
| `RAPIDAPI_API_KEY` | No | Flight Fare Search (RapidAPI) — real prices + future dates; slow (~40s); preferred over AviationStack when set |

## Key implementation notes

**Two-phase LLM call (`_call_llm`):** Phase 1 runs up to `max_tool_rounds=3` with tools enabled; breaks early if model returns text. Phase 2 always runs with `response_format` enforced and no tools. This is required — combining `tools` and `response_format` in one call causes the model to exit without producing structured JSON.

**IATA validation in `_execute_tool_call`:** Before calling either flight API, the model's `origin_city`/`destination_city` args are validated with `^[A-Z]{3}$`. If invalid (city name sent instead of code), an error JSON is returned so the model retries with the correct code.

**`_maybe_refresh_flights` is disabled (`pass`)** — the old implementation did `arr_iata=dest_text[:3].upper()` (first 3 chars of a city name), which was always wrong. Flight data is fetched on-demand by the LLM tool instead.

**fpdf2 latin-1 constraint:** `_s()` in `services/pdf.py` translates common Unicode via `_UNICODE_MAP` then encodes to latin-1 with `errors="replace"`. Every string that touches fpdf must go through `_s()` — including user-supplied `draft` values, assistant messages, and dest names.

## Pending features (as of session ending 2026-04-28)

- **Feature 3 — Fixed right sidebar:** CSS `position: sticky` approach was attempted but did not work. Two selectors tried: (1) `div[data-testid="column"]:nth-of-type(2) > div:first-child` inner wrapper, (2) `div[data-testid="column"]:nth-of-type(2)` + `align-items: flex-start` on `stHorizontalBlock`. Neither produced a pinned panel. Needs a different approach (possibly JS-based or Streamlit custom component).
- **Feature 4 — Field locking prompt tightening:** Tighten system prompt so model locks fields on clear user intent without asking for explicit confirmation.
- **Feature 5 — "Share my location & time" button:** Rename geolocation button, add `context_granted` flag to `user_context`, update system prompt to suppress "where are you?" when context is known.
