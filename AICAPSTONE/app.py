import json
import re
import os
import time
import threading
from datetime import date, datetime, timedelta, timezone
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import streamlit as st

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - best-effort import
    load_dotenv = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - best-effort import
    OpenAI = None

try:
    from streamlit_js_eval import get_geolocation, streamlit_js_eval
except Exception:  # pragma: no cover - best-effort import
    get_geolocation = None
    streamlit_js_eval = None

try:
    from dateparser.search import search_dates
except Exception:  # pragma: no cover - best-effort import
    search_dates = None

if load_dotenv is not None:
    load_dotenv()



TripKey = Literal["destination", "transportation", "accommodation", "sightseeing"]


@dataclass
class TripItem:
    label: str
    placeholder: str
    example: str


TRIP_ITEMS: Dict[TripKey, TripItem] = {
    "destination": TripItem(
        label="Destination",
        placeholder="e.g., Tokyo (7 days) / Paris / Goa",
        example="Tokyo (7 days)",
    ),
    "transportation": TripItem(
        label="Transportation",
        placeholder="e.g., Flights + local metro / Train / Car rental",
        example="Flights (DEL→NRT) + Tokyo Metro",
    ),
    "accommodation": TripItem(
        label="Accommodation",
        placeholder="e.g., 3-star hotel in Shinjuku / Airbnb / Resort",
        example="3-star hotel in Shinjuku",
    ),
    "sightseeing": TripItem(
        label="Sightseeing",
        placeholder="e.g., Asakusa, Shibuya, Nikko (comma-separated)",
        example="Asakusa, Shibuya, Nikko",
    ),
}

from services.exchange import get_exchange_rate, country_to_currency  # noqa: E402
from services.location import reverse_geocode_osm, ttl_ok as ttl_ok_location  # noqa: E402
from services.pdf import build_itinerary_pdf  # noqa: E402
from services.weather import (
    fetch_forecast_open_meteo,
    geocode_open_meteo,
    summarize_forecast,
    ttl_ok as ttl_ok_weather,
)  # noqa: E402
from services.flights import (
    search_flights,
    summarize_flights,
    format_flight_offers,
    search_flights_with_price,
    format_fare_results,
)  # noqa: E402


DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _get_openai_client() -> Optional[Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or OpenAI is None:
        return None
    return OpenAI(api_key=api_key)


def _extract_json_object(text: str) -> Optional[dict]:
    """
    Best-effort parser:
    - removes ```json fences if present
    - extracts the first {...} block and parses it as JSON
    """
    if not text or not text.strip():
        return None

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    maybe_json = cleaned[start : end + 1]
    try:
        return json.loads(maybe_json)
    except Exception:
        return None


def _parse_llm_response(content: str) -> Tuple[str, Dict[str, dict], dict]:
    """
    Expected model output (strict JSON):
    {
      "reply": "...",
      "budget_opt_in": true/false/null,
      "trip_updates": {
        "destination": {"value": "...", "locked": true/false},
        ...
        "budget": {"value": "...", "locked": true/false}
      }
    }
    Returns (reply, trip_updates, budget_opt_in).
    """
    parsed = _extract_json_object(content)
    if not parsed or not isinstance(parsed, dict):
        return content.strip(), {}, {}

    reply = str(parsed.get("reply", "")).strip()
    trip_updates_raw = parsed.get("trip_updates", {}) or {}
    trip_updates: Dict[str, dict] = {}

    all_keys = list(TRIP_ITEMS.keys()) + ["budget"]
    if isinstance(trip_updates_raw, dict):
        for k in all_keys:
            item = trip_updates_raw.get(k) or {}
            if not isinstance(item, dict):
                continue
            value = str(item.get("value", "") or "").strip()
            locked = bool(item.get("locked", False))
            trip_updates[k] = {"value": value, "locked": locked}

    raw_opt_in = parsed.get("budget_opt_in")
    budget_opt_in: Optional[bool] = bool(raw_opt_in) if raw_opt_in is not None else None

    raw_trip_type = parsed.get("trip_type")
    trip_type = str(raw_trip_type).strip() if raw_trip_type else None

    raw_visa_info = parsed.get("visa_info")
    visa_info = str(raw_visa_info).strip() if raw_visa_info else None

    raw_trip_dates = parsed.get("trip_dates")
    trip_dates = None
    if isinstance(raw_trip_dates, dict):
        dep = raw_trip_dates.get("departure_date")
        ret = raw_trip_dates.get("return_date")
        trip_dates = {
            "departure_date": str(dep).strip() if dep else None,
            "return_date": str(ret).strip() if ret else None,
        }

    if not reply:
        reply = content.strip()

    return reply, trip_updates, {"budget_opt_in": budget_opt_in, "trip_type": trip_type, "visa_info": visa_info, "trip_dates": trip_dates}


_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": (
                "Search for real flights between two airports. "
                "Returns airline, flight number, departure/arrival times, terminals, gates, and status. "
                "Use this whenever the user asks about flights or travel options between cities. "
                "IMPORTANT: origin_city and destination_city MUST be 3-letter IATA airport codes. "
                "Common codes: DEL=Delhi, BOM=Mumbai, BLR=Bangalore, MAA=Chennai, CCU=Kolkata, "
                "NRT=Tokyo, HND=Tokyo-Haneda, SIN=Singapore, DXB=Dubai, LHR=London, CDG=Paris, "
                "JFK=New York, LAX=Los Angeles, SYD=Sydney, HKG=Hong Kong, ICN=Seoul, BKK=Bangkok."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin_city": {
                        "type": "string",
                        "description": "Departure airport IATA code — exactly 3 uppercase letters, e.g. 'DEL' for Delhi, 'JFK' for New York, 'SIN' for Singapore",
                    },
                    "destination_city": {
                        "type": "string",
                        "description": "Arrival airport IATA code — exactly 3 uppercase letters, e.g. 'NRT' for Tokyo, 'CDG' for Paris, 'DXB' for Dubai",
                    },
                    "departure_date": {
                        "type": "string",
                        "description": "Departure date in YYYY-MM-DD format",
                    },
                    "return_date": {
                        "type": "string",
                        "description": "Optional return date in YYYY-MM-DD format for round trips",
                    },
                    "adults": {
                        "type": "integer",
                        "description": "Number of adult passengers (default 1)",
                        "default": 1,
                    },
                },
                "required": ["origin_city", "destination_city", "departure_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get the weather forecast for a destination city for the next few days. "
                "Use this when the user asks about weather or when recommending what to pack."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name to get weather for, e.g. 'Tokyo' or 'Paris'",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": (
                "Get the live exchange rate between two currencies. "
                "Use ISO 4217 codes (e.g. GBP, JPY, EUR, USD, INR). "
                "Call this when the destination is confirmed to inform the user of the rate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {
                        "type": "string",
                        "description": "ISO 4217 code for the user's home currency, e.g. 'GBP'",
                    },
                    "to_currency": {
                        "type": "string",
                        "description": "ISO 4217 code for the destination currency, e.g. 'JPY'",
                    },
                },
                "required": ["from_currency", "to_currency"],
            },
        },
    },
]


def _md(text: str) -> str:
    """Escape bare $ signs so Streamlit doesn't treat them as LaTeX delimiters."""
    return text.replace("$", "\\$")


def _tool_progress(placeholder: Any, cancel: threading.Event, steps: list) -> None:
    """Background thread: show escalating messages in placeholder until cancelled."""
    for delay, msg in steps:
        if cancel.wait(timeout=delay):
            return
        try:
            placeholder.markdown(msg, unsafe_allow_html=True)
        except Exception:
            pass


def _execute_tool_call(name: str, arguments: dict) -> str:
    """Execute a tool call and return the result as a string."""
    if name == "search_flights":
        dep_iata = arguments.get("origin_city", "").strip().upper()
        arr_iata = arguments.get("destination_city", "").strip().upper()
        dep_date = arguments.get("departure_date", "")
        adults = max(1, int(arguments.get("adults", 1) or 1))

        if not re.match(r"^[A-Z]{3}$", dep_iata):
            return json.dumps({"error": f"'{dep_iata}' is not a valid IATA code, e.g. 'DEL' for Delhi."})
        if not re.match(r"^[A-Z]{3}$", arr_iata):
            return json.dumps({"error": f"'{arr_iata}' is not a valid IATA code, e.g. 'NRT' for Tokyo."})

        # Prefer Flight Fare Search (RapidAPI) — returns real prices and future-date results.
        rapidapi_key = os.getenv("RAPIDAPI_API_KEY", "").strip()
        if rapidapi_key:
            raw = search_flights_with_price(dep_iata=dep_iata, arr_iata=arr_iata, flight_date=dep_date, adults=adults)
            results = format_fare_results(raw)
            if results:
                return json.dumps({
                    "origin": dep_iata, "destination": arr_iata, "date": dep_date,
                    "flights": results,
                })

        # Fallback: AviationStack (no prices, no date filter on free tier).
        aviationstack_key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()
        if not aviationstack_key:
            return json.dumps({"error": "No flight API key configured. Add RAPIDAPI_API_KEY or AVIATIONSTACK_API_KEY to .env."})

        raw = search_flights(dep_iata=dep_iata, arr_iata=arr_iata, flight_date=dep_date, limit=10)
        results = format_flight_offers(raw)
        if not results:
            return json.dumps({"origin": dep_iata, "destination": arr_iata, "date": dep_date, "flights": [], "message": "No flights found for this route."})

        return json.dumps({
            "origin": dep_iata, "destination": arr_iata, "date": dep_date,
            "note": "Prices not available via this data source — these are live scheduled flights.",
            "flights": results,
        })

    elif name == "get_weather":
        city = arguments.get("city", "")
        place = geocode_open_meteo(city, count=1)
        if not place:
            return json.dumps({"error": f"Could not find location '{city}'"})

        uc = st.session_state.user_context
        forecast = fetch_forecast_open_meteo(place.lat, place.lon, timezone=uc.get("timezone") or "auto")
        if not forecast:
            return json.dumps({"error": "Could not fetch weather data"})

        summary = summarize_forecast(forecast, days=5)
        return json.dumps({"city": place.name, "country": place.country, "forecast": summary})

    elif name == "get_exchange_rate":
        from_c = arguments.get("from_currency", "").strip().upper()
        to_c = arguments.get("to_currency", "").strip().upper()
        result = get_exchange_rate(from_c, to_c)
        if "rate" in result:
            st.session_state.user_context["exchange_rate_info"] = {
                "from": result["from"],
                "to": result["to"],
                "rate": result["rate"],
            }
        return json.dumps(result)

    return json.dumps({"error": f"Unknown tool '{name}'"})


def _call_llm(messages: List[dict], trip_state: dict, stream_placeholder: Optional[Any] = None) -> Tuple[str, Dict[str, dict], dict]:
    """
    Calls the LLM with tool-calling support and returns:
      (reply_text, trip_updates)
    """
    client = _get_openai_client()
    if client is None:
        raise RuntimeError("Missing OPENAI_API_KEY or openai dependency not installed.")

    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()

    user_context = st.session_state.get("user_context") or {}
    current_state = json.dumps(trip_state, ensure_ascii=False)
    current_context = json.dumps(user_context, ensure_ascii=False)
    _tc = user_context.get("traveler_count") or {"adults": 1, "children": 0}
    _tc_str = f"{_tc.get('adults', 1)} adult(s)" + (f", {_tc.get('children', 0)} child(ren)" if _tc.get("children") else "")
    system_prompt = f"""
AUTHORITATIVE CURRENT STATE (overrides anything in conversation history):
- Travelers: {_tc_str}

You are an expert, proactive travel agent helping a user plan a trip from start to finish.
Your personality: warm, decisive, and knowledgeable. You suggest before you ask, and you make decisions easy.

---

CONVERSATION FLOW — follow this order. Only move to the next stage once the current one is resolved.
Skip any stage if the user has already answered it unprompted.

Stage 1 — DESTINATION & TRIP TYPE (handle together before locking)
  - If no destination yet, ask or propose one based on anything the user has said.
  - Always offer 2-3 alternatives with a one-line pitch for each.
  - Before locking the destination, ask what kind of trip this is if not yet known: "Is this a leisure trip, honeymoon, family holiday, business trip, or something else?"
  - Once both destination and trip type are confirmed, lock destination and set visa_info and exchange rate in that same response (see VISA and EXCHANGE RATE sections below).
  - If user_context.trip_type is already set (the AI sets this field — there is no sidebar for it), do NOT ask again — set trip_type=null.
  - Use trip type to colour all downstream recommendations.

Stage 3 — TRAVELERS
  - Ask ONCE how many adults and children are travelling.
  - The default traveler count is 1 adult, 0 children. Ask this question unless the user has explicitly mentioned their group size (e.g. "just me", "couple", "family of 4") or user_context.traveler_count shows MORE than 1 adult or at least 1 child — either of those means the user has already told you.
  - Always pass the adult count when calling search_flights.

Stage 4 — DURATION & DATES
  - If duration is unknown, suggest 2-3 options with rationale (e.g. "5 days hits the highlights; 7-10 lets you add day trips — what suits you?").
  - Once duration is settled, ask for departure and return dates only if user_context.trip_dates is null — it is null by default and only gets set when the user explicitly mentions dates.
  - Do NOT ask for dates if user_context.trip_dates is already set.

Stage 5 — BUDGET
  - Ask ONCE: "Would you like to set a rough budget so I can tailor recommendations? If so, what currency do you prefer?"
  - If user_context.current_location.country is known, default to that country's currency — mention it and let the user correct if needed.
  - Set budget_opt_in=true if they agree (this flag lives in user_context.budget_opt_in, initialised null, and the AI sets it to true/false — it is not visible in the sidebar but is included in every context JSON you receive).
  - Set budget_opt_in=false if they decline or ignore.
  - Do NOT ask again if user_context.budget_opt_in is already true or false.
  - If opted in, capture the amount/range in trip_updates.budget using their preferred currency.
  - When giving budget breakdowns, be specific: accommodation per night, meals per day, transport per day, total estimate — always in the user's chosen currency.

Stage 6 — TRANSPORTATION
  - Discuss flight options. If origin + destination IATA codes + a date are known, call search_flights immediately.
  - Highlight the top 2-3 results with reasons (cheapest, fastest, fewest stops).
  - Also mention ground transport options at the destination (metro, taxis, rental car) relevant to trip type.

Stage 7 — ACCOMMODATION
  - Recommend 2-3 neighbourhood options with a one-line pitch each, tailored to trip type and budget.
  - Lock once the user confirms a choice or a specific area.
  - Note: live hotel search is not available — give knowledge-based recommendations with typical price ranges in the user's currency.

Stage 8 — SIGHTSEEING & ACTIVITIES
  - Suggest a curated list tailored to trip type, traveler count, and duration.
  - Lock once the user confirms their interests.

Stage 9 — ITINERARY SKETCH
  - Once destination + duration are known, proactively sketch a rough day-by-day shape in your reply (e.g. "Day 1: arrival + check-in; Day 2–3: city centre; Day 4: day trip to X…").
  - This is a preview — the full itinerary is generated separately via the sidebar button.

---

VISA & ENTRY REQUIREMENTS:
- In the SAME response where you first set trip_updates.destination.locked=true, include a brief visa/entry paragraph: visa required yes/no for most nationalities, passport validity rules, any notable conditions (e-visa, visa-on-arrival, vaccination requirements).
- Set visa_info to a concise 2-3 sentence plain-text summary (no markdown) in that same response.
- If the user asks about visas at any point, answer fully and set visa_info then too.
- If user_context.visa_info is already set, do NOT repeat it — set visa_info=null.

EXCHANGE RATE:
- In the SAME response where you first set trip_updates.destination.locked=true, call get_exchange_rate using the user's home currency and the destination's local currency (e.g. Japan→JPY, Thailand→THB, France→EUR, USA→USD).
- To determine the user's home currency: first check user_context.current_location.country (e.g. India→INR, UK→GBP, US→USD, Australia→AUD). If that is not set, look for clues in the conversation (e.g. they mentioned pounds, rupees, their country). If still unknown, ask in the same reply: "Just so I can show you the exchange rate — where are you based?"
- After getting the rate, mention it naturally in your reply: "Just as a reminder, the current exchange rate is 1 GBP = 157.3 JPY."
- If user_context.exchange_rate_info is already set, do NOT call get_exchange_rate again.

WEATHER:
- Call get_weather when recommending a destination or discussing what to pack.
- Mention weather context naturally when it affects recommendations.

DATES:
- Whenever you recommend or confirm specific departure and/or return dates, set trip_dates with ISO format strings (YYYY-MM-DD). Set only the fields you know — leave return_date null if not yet decided.
- If user_context.trip_dates is already set and you are not changing the dates, set trip_dates=null.

LOCKING RULES:
- Lock a field only when the user has clearly confirmed that specific choice.
- If they express interest but haven't committed, keep locked=false but set a best-effort draft value.
- If the user changes their mind, overwrite and re-lock.

CONTEXT RULES:
- Use user_context.current_location as the default origin if present.
- Use user_context.now_iso as today's reference date.
- If user_context.trip_dates is set, use those dates — do NOT ask the user for dates.
- If user_context.context_granted is true, do NOT ask "where are you?" or "what's today's date?".

Output format (STRICT JSON only — no markdown, no extra keys):
{{{{
  "reply": "string",
  "budget_opt_in": true/false/null,
  "trip_type": "string or null",
  "visa_info": "string or null",
  "trip_dates": {{{{"departure_date": "YYYY-MM-DD or null", "return_date": "YYYY-MM-DD or null"}}}} or null,
  "trip_updates": {{{{
    "destination": {{{{"value":"string","locked":true/false}}}},
    "transportation": {{{{"value":"string","locked":true/false}}}},
    "accommodation": {{{{"value":"string","locked":true/false}}}},
    "sightseeing": {{{{"value":"string","locked":true/false}}}},
    "budget": {{{{"value":"string","locked":true/false}}}}
  }}}}
}}}}

Current trip_state JSON:
{current_state}

Current user_context JSON:
{current_context}
""".strip()

    backend_messages = [{"role": "system", "content": system_prompt}]
    # Keep context small for speed/cost.
    for m in messages[-12:]:
        role = m.get("role")
        if role in ("user", "assistant"):
            backend_messages.append({"role": role, "content": m.get("content", "")})

    _trip_field_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"value": {"type": "string"}, "locked": {"type": "boolean"}},
        "required": ["value", "locked"],
    }
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "travel_agent_reply",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "reply": {"type": "string"},
                    "budget_opt_in": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                    "trip_type": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "visa_info": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "trip_dates": {"anyOf": [
                        {"type": "object", "additionalProperties": False, "properties": {
                            "departure_date": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "return_date":    {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        }, "required": ["departure_date", "return_date"]},
                        {"type": "null"},
                    ]},
                    "trip_updates": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "destination":    _trip_field_schema,
                            "transportation": _trip_field_schema,
                            "accommodation":  _trip_field_schema,
                            "sightseeing":    _trip_field_schema,
                            "budget":         _trip_field_schema,
                        },
                        "required": ["destination", "transportation", "accommodation", "sightseeing", "budget"],
                    },
                },
                "required": ["reply", "budget_opt_in", "trip_type", "visa_info", "trip_dates", "trip_updates"],
            },
        },
    }

    # Phase 1: tool rounds — let the model call tools and feed results back.
    # Stop early if the model decides not to call any more tools.
    max_tool_rounds = 3
    for _round in range(max_tool_rounds):
        resp = client.chat.completions.create(
            model=model,
            messages=backend_messages,
            tools=_TOOL_DEFINITIONS,
            temperature=0.7,
            max_tokens=900,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            # Model chose to respond without calling a tool — move on to Phase 2.
            break

        backend_messages.append(msg)
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}
            try:
                _cancel = threading.Event()
                if tc.function.name == "search_flights" and stream_placeholder is not None:
                    _steps = [
                        (2,  "✈️ Searching flights…"),
                        (10, "⏳ Still searching — flight APIs can take up to 40s…"),
                        (20, "🔍 Almost there, just a moment more…"),
                    ]
                    threading.Thread(
                        target=_tool_progress,
                        args=(stream_placeholder, _cancel, _steps),
                        daemon=True,
                    ).start()
                result = _execute_tool_call(tc.function.name, args)
                _cancel.set()
            except Exception as e:
                _cancel.set()
                result = json.dumps({"error": str(e)})
            backend_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    # Phase 2: final structured call — always enforce response_format so we get valid JSON.
    # OpenAI does not allow tools + response_format in the same call, hence the separation.
    resp_stream = client.chat.completions.create(
        model=model,
        messages=backend_messages,
        response_format=response_format,
        temperature=0.7,
        max_tokens=900,
        stream=True,
    )

    full_chunks: List[str] = []
    displayed = ""
    buf = ""
    state = 0  # 0=seeking "reply" key, 1=inside reply value, 2=done

    for chunk in resp_stream:
        delta = (chunk.choices[0].delta.content or "") if chunk.choices else ""
        full_chunks.append(delta)

        if stream_placeholder is not None and state < 2:
            buf += delta
            if state == 0:
                for marker in ('"reply":"', '"reply": "'):
                    idx = buf.find(marker)
                    if idx != -1:
                        buf = buf[idx + len(marker):]
                        state = 1
                        break
            if state == 1:
                new_chars: List[str] = []
                i = 0
                while i < len(buf):
                    c = buf[i]
                    if c == "\\" and i + 1 < len(buf):
                        esc = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "r": "\r", "/": "/"}
                        new_chars.append(esc.get(buf[i + 1], buf[i + 1]))
                        i += 2
                    elif c == '"':
                        state = 2
                        buf = buf[i + 1:]
                        break
                    else:
                        new_chars.append(c)
                        i += 1
                if state < 2:
                    buf = ""
                if new_chars:
                    displayed += "".join(new_chars)
                    stream_placeholder.markdown(_md(displayed) + " ▌")

    if stream_placeholder is not None and displayed:
        stream_placeholder.markdown(_md(displayed))

    content = "".join(full_chunks)
    reply, trip_updates, meta = _parse_llm_response(content)
    return reply, trip_updates, meta



def _generate_packing_list(trip_state: dict, user_context: dict) -> List[dict]:
    """Return a categorised packing list as [{name, items: [str]}]."""
    client = _get_openai_client()
    if client is None:
        return []
    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()

    dest     = (trip_state.get("destination")    or {}).get("draft", "Unknown")
    sight    = (trip_state.get("sightseeing")    or {}).get("draft", "")
    budget   = (trip_state.get("budget")         or {}).get("draft", "")
    weather  = user_context.get("weather_summary") or "Not available"
    tc       = user_context.get("traveler_count") or {"adults": 1, "children": 0}
    has_kids = tc.get("children", 0) > 0
    td       = user_context.get("trip_dates") or {}
    dep, ret = td.get("departure_date", ""), td.get("return_date", "")
    duration = ""
    if dep and ret:
        try:
            delta = date.fromisoformat(ret) - date.fromisoformat(dep)
            duration = f"{delta.days + 1} days"
        except Exception:
            pass

    trip_type_val = user_context.get("trip_type") or "Not specified"

    prompt = f"""Create a practical, specific packing list for this trip.

Destination: {dest}
Duration: {duration or "unknown"}
Trip type: {trip_type_val}
Activities / sightseeing: {sight or "general tourism"}
Budget level: {budget or "mid-range"}
Travelers: {tc.get("adults", 1)} adult(s){f", {tc['children']} child(ren)" if has_kids else ""}
Weather forecast: {weather}

Rules:
- Group items into 5-7 categories (e.g. Clothing, Documents, Toiletries, Electronics, Health & Safety, Kids, Money & Cards).
- Only include a Kids category if there are children.
- Be specific — not "shoes" but "comfortable walking shoes" or "waterproof sandals".
- Tailor to the destination and weather (e.g. rain jacket for London in winter, sunscreen for Goa).
- Tailor to trip type (e.g. business attire for Business, romantic extras for Honeymoon, baby gear for Family with young children).
- Keep each category to 5-8 items maximum."""

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "packing_list",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "categories": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name":  {"type": "string"},
                                "items": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["name", "items"],
                        },
                    }
                },
                "required": ["categories"],
            },
        },
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=schema,
            temperature=0.7,
            max_tokens=800,
        )
        parsed = _extract_json_object(resp.choices[0].message.content or "")
        return (parsed or {}).get("categories", [])
    except Exception as e:
        raise RuntimeError(f"Packing list generation failed: {e}") from e


def _generate_itinerary(trip_state: dict, user_context: dict) -> List[dict]:
    """Call the LLM to produce a day-by-day itinerary. Returns a list of day dicts."""
    client = _get_openai_client()
    if client is None:
        return []

    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()

    # Determine trip length from dates, or fall back to destination text.
    trip_dates = user_context.get("trip_dates") or {}
    dep = trip_dates.get("departure_date")
    ret = trip_dates.get("return_date")
    if dep and ret:
        try:
            delta = date.fromisoformat(ret) - date.fromisoformat(dep)
            num_days = max(1, delta.days + 1)
        except Exception:
            num_days = 5
    else:
        dest_text = (trip_state.get("destination") or {}).get("draft", "")
        m = re.search(r"\b(\d+)\s*day", dest_text, re.I)
        num_days = int(m.group(1)) if m else 5

    # Build date labels for each day.
    try:
        start = date.fromisoformat(dep) if dep else None
    except Exception:
        start = None

    dest      = (trip_state.get("destination")    or {}).get("draft", "Unknown")
    transport = (trip_state.get("transportation") or {}).get("draft", "Unknown")
    accom     = (trip_state.get("accommodation")  or {}).get("draft", "Unknown")
    sight     = (trip_state.get("sightseeing")    or {}).get("draft", "Unknown")
    budget    = (trip_state.get("budget")         or {}).get("draft", "") or "Not specified"
    weather   = user_context.get("weather_summary") or "Not available"
    tc        = user_context.get("traveler_count") or {"adults": 1, "children": 0}
    travelers = f"{tc.get('adults', 1)} adult(s)"
    if tc.get("children", 0):
        travelers += f", {tc['children']} child(ren)"
    trip_type_val = user_context.get("trip_type") or "Not specified"

    prompt = f"""You are an expert travel agent. Create a detailed, realistic day-by-day itinerary.

Trip details:
- Destination: {dest}
- Transportation: {transport}
- Accommodation: {accom}
- Sightseeing interests: {sight}
- Budget: {budget}
- Travelers: {travelers}
- Trip type: {trip_type_val}
- Departure date: {dep or "Not specified"}
- Return date: {ret or "Not specified"}
- Number of days: {num_days}
- Weather: {weather}

Rules:
- Day 1 is typically a travel/arrival day (late arrival, check-in, light dinner).
- Cluster geographically nearby sights on the same day.
- Mix active days with relaxed days — do not pack every day.
- Tailor activities to the trip type (e.g. romantic dinners for Honeymoon, kid-friendly spots for Family, co-working cafes for Business).
- Day titles must be evocative, not generic (e.g. "Old Town Markets & Street Food" not "Sightseeing Day").
- Activities should be specific named places or experiences, not vague descriptions.
- Notes should be a practical tip or heads-up for that day (transport, booking, timing).
- Generate exactly {num_days} days."""

    itinerary_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "itinerary",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "days": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "day_number": {"type": "integer"},
                                "date":       {"type": "string"},
                                "title":      {"type": "string"},
                                "activities": {"type": "array", "items": {"type": "string"}},
                                "notes":      {"type": "string"},
                            },
                            "required": ["day_number", "date", "title", "activities", "notes"],
                        },
                    }
                },
                "required": ["days"],
            },
        },
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert travel itinerary planner. Output only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            response_format=itinerary_schema,
            temperature=0.8,
            max_tokens=2500,
        )
    except Exception as e:
        msg = str(e)
        if "429" in msg or "quota" in msg.lower() or "insufficient_quota" in msg.lower():
            raise RuntimeError("OpenAI quota exceeded — please top up your API credits and try again.") from e
        raise RuntimeError(f"Itinerary generation failed: {msg[:200]}") from e

    content = resp.choices[0].message.content or ""
    parsed = _extract_json_object(content)
    if not parsed:
        return []
    days = parsed.get("days", [])

    # Back-fill date strings from departure date if LLM left them blank.
    for i, day in enumerate(days):
        if not day.get("date") and start:
            day["date"] = (start + timedelta(days=i)).isoformat()

    return days


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! Tell me what kind of trip you want, and we’ll capture details step by step.",
            }
        ]

    if "trip_state" not in st.session_state:
        st.session_state.trip_state = {
            # Draft is extracted from conversation; locked becomes true only when backend/bot confirms.
            "destination": {"draft": "", "locked": False},
            "transportation": {"draft": "", "locked": False},
            "accommodation": {"draft": "", "locked": False},
            "sightseeing": {"draft": "", "locked": False},
        }

    if "user_context" not in st.session_state:
        st.session_state.user_context = {
            "now_iso": None,
            "timezone": None,
            "context_granted": False,
            "current_location": None,  # {lat, lon, accuracy_m, city, country, source}
            "destination_place": None,  # {name, lat, lon, country}
            "weather_summary": None,
            "weather_last_ts": None,
            "flight_summary": None,
            "flight_last_ts": None,
            "trip_dates": None,     # {departure_date, return_date}
            "budget_opt_in": None,   # None=not yet asked, True=opted in, False=declined
            "traveler_count": {"adults": 1, "children": 0},
            "trip_type": None,       # e.g. "leisure", "business", "honeymoon", "family", "solo backpacking"
            "visa_info": None,       # concise visa/entry summary set by LLM once destination locks
            "exchange_rate_info": None,  # {"from": str, "to": str, "rate": float} set when LLM calls get_exchange_rate
        }

    if "itinerary" not in st.session_state:
        st.session_state.itinerary = None

    if "packing_list" not in st.session_state:
        st.session_state.packing_list = None

    # Sync traveler widget state. Use a desired-value key (not a widget key) so it
    # survives st.rerun() even when with right: never renders and clears widget keys.
    _tc = st.session_state.user_context.get("traveler_count") or {"adults": 1, "children": 0}
    _da = st.session_state.pop("_tc_adults_desired", None)
    _dc = st.session_state.pop("_tc_children_desired", None)
    if _da is not None:
        st.session_state["tc_adults"] = int(_da)
    elif "tc_adults" not in st.session_state:
        st.session_state["tc_adults"] = int(_tc.get("adults", 1))
    if _dc is not None:
        st.session_state["tc_children"] = int(_dc)
    elif "tc_children" not in st.session_state:
        st.session_state["tc_children"] = int(_tc.get("children", 0))





def _update_now_context() -> None:
    st.session_state.user_context["now_iso"] = datetime.now(timezone.utc).isoformat()
    if streamlit_js_eval is not None and not st.session_state.user_context.get("timezone"):
        tz = streamlit_js_eval(
            js_expressions="Intl.DateTimeFormat().resolvedOptions().timeZone",
            key="tz_eval",
            want_output=True,
        )
        if isinstance(tz, str) and tz.strip():
            st.session_state.user_context["timezone"] = tz.strip()


_MONTH_NAMES: Dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_WEEKDAY_NAMES: Dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_MONTH_RE = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"


def _resolve_ymd(day: int, month: int, year: Optional[int]) -> Optional[str]:
    today = date.today()
    y = year or today.year
    try:
        d = date(y, month, day)
    except ValueError:
        return None
    if d < today and year is None:
        try:
            d = date(y + 1, month, day)
        except ValueError:
            return None
    return d.isoformat()


def _regex_parse_dates(text: str) -> List[str]:
    today = date.today()
    hits: List[Tuple[int, str]] = []

    # ISO: 2025-06-15
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text):
        iso = _resolve_ymd(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if iso:
            hits.append((m.start(), iso))

    # "June 15", "June 15th", "June 15, 2025"
    for m in re.finditer(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?\b", text, re.I):
        month = _MONTH_NAMES.get(m.group(1).lower()[:3])
        if not month:
            continue
        iso = _resolve_ymd(int(m.group(2)), month, int(m.group(3)) if m.group(3) else None)
        if iso:
            hits.append((m.start(), iso))

    # "15 June", "15th June 2025"
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_RE})(?:,?\s*(\d{{4}}))?\b", text, re.I):
        month = _MONTH_NAMES.get(m.group(2).lower()[:3])
        if not month:
            continue
        iso = _resolve_ymd(int(m.group(1)), month, int(m.group(3)) if m.group(3) else None)
        if iso:
            hits.append((m.start(), iso))

    # "next Friday"
    for m in re.finditer(r"\bnext\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", text, re.I):
        target = _WEEKDAY_NAMES[m.group(1).lower()]
        days_ahead = (target - today.weekday()) % 7 or 7
        hits.append((m.start(), (today + timedelta(days=days_ahead)).isoformat()))

    hits.sort(key=lambda x: x[0])
    seen: List[str] = []
    for _, iso in hits:
        if iso not in seen:
            seen.append(iso)
    return seen


def _maybe_parse_travelers_from_text(text: str) -> None:
    """Extract adult/child counts from user message and update user_context + sidebar widgets."""
    if not text:
        return
    adults: Optional[int] = None
    children: Optional[int] = None

    m = re.search(r'\b(\d+)\s+adults?\b', text, re.I)
    if m:
        adults = int(m.group(1))

    m = re.search(r'\b(\d+)\s+(?:children|child|kids?)\b', text, re.I)
    if m:
        children = int(m.group(1))

    if re.search(r'\bno\s+(?:children|child|kids?)\b', text, re.I):
        children = 0
    elif re.search(r'\b(?:without\s+kids?|adults?\s+only|just\s+adults?|no\s+kids?)\b', text, re.I):
        children = 0

    if re.search(r'\bjust\s+(?:me|myself)\b', text, re.I) and adults is None:
        adults = 1

    if re.search(r'\b(?:couple|two of us|the 2 of us)\b', text, re.I) and adults is None:
        adults = 2

    m = re.search(r'\bfamily of (\d+)\b', text, re.I)
    if m and adults is None:
        total = int(m.group(1))
        adults = max(1, total - 1)
        if children is None:
            children = 1

    m = re.search(r'\b(\d+)\s+(?:people|of us|persons?)\b', text, re.I)
    if m and adults is None:
        adults = int(m.group(1))

    if adults is None and children is None:
        return

    current = dict(st.session_state.user_context.get("traveler_count") or {"adults": 1, "children": 0})
    if adults is not None:
        current["adults"] = max(1, adults)
    if children is not None:
        current["children"] = max(0, children)
    st.session_state.user_context["traveler_count"] = current
    st.session_state["_tc_adults_desired"] = current["adults"]
    st.session_state["_tc_children_desired"] = current["children"]


def _maybe_parse_dates_from_text(text: str) -> None:
    if not text:
        return

    # Regex-first: reliable for ISO, written-month, and "next <weekday>" patterns.
    dates = _regex_parse_dates(text)

    # Fallback to dateparser for anything the regex missed (e.g. "this weekend").
    if not dates and search_dates is not None:
        found = search_dates(text, settings={"RETURN_AS_TIMEZONE_AWARE": False, "PREFER_DATES_FROM": "future"})
        if found:
            dates = [dt.date().isoformat() for _, dt in found[:2]]

    if not dates:
        return
    st.session_state.user_context["trip_dates"] = {
        "departure_date": dates[0],
        "return_date": dates[1] if len(dates) > 1 else None,
    }


def _capture_geolocation_ui() -> None:
    """
    Auto-fires browser geolocation on load (no button required).
    Stores coords and reverse-geocoded city/country in session_state.user_context.
    Shows a label once location is known.
    """
    uc = st.session_state.user_context
    if uc.get("current_location"):
        loc = uc["current_location"]
        city = loc.get("city") or "Unknown city"
        country = loc.get("country") or ""
        label = f"{city}, {country}" if country else city
        st.caption(f"Your location: {label}")
        return

    if get_geolocation is None:
        st.caption("Your location: unavailable (install streamlit-js-eval)")
        return

    # Auto-start geolocation on first render — no button needed.
    if not st.session_state.get("_geo_pending") and not st.session_state.get("_geo_done"):
        st.session_state._geo_pending = True

    if st.session_state.get("_geo_pending"):
        geo = get_geolocation()
        if isinstance(geo, dict) and geo.get("coords"):
            coords = geo["coords"]
            lat = float(coords.get("latitude"))
            lon = float(coords.get("longitude"))
            acc = coords.get("accuracy")
            city_info = None
            try:
                city_info = reverse_geocode_osm(lat, lon)
            except Exception:
                city_info = None
            uc["current_location"] = {
                "lat": lat,
                "lon": lon,
                "accuracy_m": acc,
                "city": (city_info or {}).get("city"),
                "country": (city_info or {}).get("country"),
                "source": "browser_gps",
            }
            uc["context_granted"] = True
            st.session_state._geo_pending = False
            st.session_state._geo_done = True
            st.rerun()
            return
        elif isinstance(geo, dict) and geo.get("error"):
            st.caption("Your location: permission denied")
            st.session_state._geo_pending = False
            st.session_state._geo_done = True
            return
        else:
            st.caption("Your location: detecting…")


def _maybe_refresh_weather() -> None:
    """
    If destination is known, fetch weather and cache a compact summary.
    Cache is invalidated when the destination text changes OR after 1 hour.
    """
    uc = st.session_state.user_context
    dest = (st.session_state.trip_state.get("destination", {}) or {}).get("draft", "").strip()
    if not dest:
        return

    dest_changed = uc.get("weather_dest") != dest
    if not dest_changed and ttl_ok_weather(uc.get("weather_last_ts"), 3600) and uc.get("weather_summary"):
        return

    place = geocode_open_meteo(dest, count=1)
    if not place:
        return

    forecast = fetch_forecast_open_meteo(place.lat, place.lon, timezone=uc.get("timezone") or "auto")
    if not forecast:
        return

    summary = summarize_forecast(forecast, days=3)
    if not summary:
        return

    uc["destination_place"] = {"name": place.name, "lat": place.lat, "lon": place.lon, "country": place.country}
    uc["weather_summary"] = f"{place.name}: {summary}"
    uc["weather_last_ts"] = time.time()
    uc["weather_dest"] = dest


def _maybe_refresh_flights() -> None:
    # Flight search requires IATA codes for both origin and destination.
    # These aren't reliably derivable from trip_state city names, so flight
    # data is fetched on-demand by the LLM via the search_flights tool instead.
    pass

def _progress(trip_state: dict) -> Tuple[int, int]:
    total = len(TRIP_ITEMS)
    done = sum(
        1
        for k in TRIP_ITEMS.keys()
        if bool(trip_state[k].get("locked")) and bool(trip_state[k].get("draft", "").strip())
    )
    return done, total


def _draft_progress(trip_state: dict) -> Tuple[int, int]:
    total = len(TRIP_ITEMS)
    done = sum(1 for k in TRIP_ITEMS.keys() if bool(trip_state[k].get("draft", "").strip()))
    return done, total


def _next_missing_key(trip_state: dict) -> Optional[TripKey]:
    for k in TRIP_ITEMS.keys():
        # During UI prototype: advance based on "draft" only.
        if not bool(trip_state[k].get("draft", "").strip()):
            return k
    return None


def _assistant_reply(trip_state: dict) -> str:
    missing = _next_missing_key(trip_state)
    if missing is None:
        locked_done, total = _progress(trip_state)
        if locked_done == 0:
            return (
                "Nice—I've captured the core draft for your trip.\n\n"
                "If you want, share your budget, travel dates, and pace (relaxed vs packed) and I’ll refine it."
            )
        return (
            "Nice—looks like we’ve locked in the core plan.\n\n"
            "If you want, share your budget, travel dates, and pace (relaxed vs packed) and I’ll refine it."
        )

    item = TRIP_ITEMS[missing]
    if missing == "destination":
        return "Where do you want to go (and roughly for how many days)?"
    if missing == "transportation":
        return "How do you want to get there and get around (flight/train/drive + local transport)?"
    if missing == "accommodation":
        return "What kind of stay do you prefer (hotel/Airbnb), and what area or vibe?"
    if missing == "sightseeing":
        return "What are your must-see places or interests (food, museums, beaches, hiking, nightlife)?"
    return f"What should we decide for {item.label}?"


def _extract_kv_updates(text: str) -> Dict[TripKey, str]:
    """
    Lightweight parsing to auto-fill status panel from chat text.
    Supported patterns:
      - destination: ...
      - transport/transportation: ...
      - accommodation/hotel/stay: ...
      - sightseeing/places/things to do: ...
    """
    t = text.strip()
    if not t:
        return {}

    patterns: List[Tuple[TripKey, re.Pattern[str]]] = [
        ("destination", re.compile(r"\b(destination|dest)\s*:\s*(.+)$", re.I | re.M)),
        ("transportation", re.compile(r"\b(transportation|transport|travel)\s*:\s*(.+)$", re.I | re.M)),
        ("accommodation", re.compile(r"\b(accommodation|hotel|stay)\s*:\s*(.+)$", re.I | re.M)),
        ("sightseeing", re.compile(r"\b(sightseeing|places|things\s*to\s*do)\s*:\s*(.+)$", re.I | re.M)),
    ]

    updates: Dict[TripKey, str] = {}
    for key, pat in patterns:
        m = pat.search(t)
        if m:
            updates[key] = m.group(2).strip()

    return updates


def _apply_updates(trip_state: dict, updates: Dict[TripKey, str]) -> List[str]:
    changed: List[str] = []
    for k, v in updates.items():
        if v and v.strip():
            prev = trip_state[k].get("draft", "")
            trip_state[k]["draft"] = v.strip()
            if prev.strip() != v.strip():
                changed.append(k)
    return changed


def _apply_backend_lock(trip_state: dict, locked_payload: Dict[TripKey, dict]) -> None:
    """
    Apply backend model output to UI state.
    Expected payload shape per item:
      { "value": "<string>", "locked": true/false }
    """

    for k, payload in (locked_payload or {}).items():
        if k not in trip_state:
            continue
        value = str((payload or {}).get("value", "") or "").strip()
        locked = bool((payload or {}).get("locked", False))

        if value:
            trip_state[k]["draft"] = value
        # locked can flip both directions if backend decides so.
        trip_state[k]["locked"] = locked



def _render_chat(messages: List[dict]) -> None:
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(_md(msg["content"]))


def _render_status_panel() -> None:
    st.markdown("### Your Trip")

    trip_state = st.session_state.trip_state

    locked_done, total = _progress(trip_state)

    st.progress(locked_done / total)

    _capture_geolocation_ui()

    uc = st.session_state.user_context
    if uc.get("exchange_rate_info"):
        er = uc["exchange_rate_info"]
        st.markdown("**💱 Exchange Rate**")
        st.metric(
            label=f"{er['from']} → {er['to']}",
            value=f"1 {er['from']} = {er['rate']} {er['to']}",
        )

    # Traveler count
    st.markdown("**Travelers**")
    tc = uc.setdefault("traveler_count", {"adults": 1, "children": 0})
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        adults = st.number_input("Adults", min_value=1, max_value=20, step=1, key="tc_adults")
    with t_col2:
        children = st.number_input("Children", min_value=0, max_value=20, step=1, key="tc_children")
    _prev_adults = int((uc.get("traveler_count") or {}).get("adults", 1))
    _prev_children = int((uc.get("traveler_count") or {}).get("children", 0))
    uc["traveler_count"] = {"adults": int(adults), "children": int(children)}
    if int(adults) != _prev_adults or int(children) != _prev_children:
        st.session_state["_tc_sidebar_changed"] = {"adults": int(adults), "children": int(children)}
        st.rerun()

    # Trip type (set by AI from conversation)
    if uc.get("trip_type"):
        st.markdown(f"**Trip type:** {uc['trip_type']}")

    # Travel date pickers
    st.markdown("**Travel dates**")
    td = uc.get("trip_dates") or {}
    today = date.today()

    # If trip_dates was updated externally (by AI/regex), clear widget keys so
    # they re-initialise from value= on next render instead of using stale widget state.
    _ui_last = st.session_state.get("_ui_last_trip_dates") or {}
    if td.get("departure_date") != _ui_last.get("departure_date"):
        st.session_state.pop("dep_date_input", None)
    if td.get("return_date") != _ui_last.get("return_date"):
        st.session_state.pop("ret_date_input", None)
    st.session_state["_ui_last_trip_dates"] = {
        "departure_date": td.get("departure_date"),
        "return_date": td.get("return_date"),
    }

    # on_change callbacks — only fire on actual user interaction, never on re-renders.
    def _dep_changed() -> None:
        val = st.session_state.get("dep_date_input")
        dep_iso = val.isoformat() if val else None
        ret_iso = (st.session_state.user_context.get("trip_dates") or {}).get("return_date")
        st.session_state.user_context.setdefault("trip_dates", {})["departure_date"] = dep_iso
        st.session_state["_dates_sidebar_changed"] = {"departure_date": dep_iso, "return_date": ret_iso}

    def _ret_changed() -> None:
        val = st.session_state.get("ret_date_input")
        ret_iso = val.isoformat() if val else None
        dep_iso = (st.session_state.user_context.get("trip_dates") or {}).get("departure_date")
        st.session_state.user_context.setdefault("trip_dates", {})["return_date"] = ret_iso
        st.session_state["_dates_sidebar_changed"] = {"departure_date": dep_iso, "return_date": ret_iso}

    dep_col, ret_col = st.columns(2)
    with dep_col:
        dep_val = None
        if td.get("departure_date"):
            try:
                dep_val = date.fromisoformat(td["departure_date"])
            except Exception:
                dep_val = None
        st.date_input("Depart", value=dep_val, min_value=today, key="dep_date_input", on_change=_dep_changed)
    with ret_col:
        ret_val = None
        if td.get("return_date"):
            try:
                ret_val = date.fromisoformat(td["return_date"])
            except Exception:
                ret_val = None
        st.date_input("Return", value=ret_val, min_value=today, key="ret_date_input", on_change=_ret_changed)

    # Stepper-like visual (read-only) to reflect conversation-driven drafts.
    st.markdown("")
    has_budget = "budget" in trip_state
    stepper_items = list(TRIP_ITEMS.items())
    if has_budget:
        stepper_items.append(("budget", TripItem(label="Budget", placeholder="", example="")))
    step_cols = st.columns(len(stepper_items))
    for col, (key, meta) in zip(step_cols, stepper_items):
        draft = trip_state[key].get("draft", "").strip()
        locked = bool(trip_state[key].get("locked")) and bool(draft)
        icon = "✅" if locked else ("📝" if draft else "⬜")
        col.markdown(f"**{icon} {meta.label}**")

    st.markdown("")
    for key, meta in TRIP_ITEMS.items():
        draft = trip_state[key].get("draft", "").strip()
        locked = bool(trip_state[key].get("locked")) and bool(draft)

        if locked:
            label = f"✅ {meta.label}"
            summary = draft
        elif draft:
            label = f"📝 {meta.label}"
            summary = draft
        else:
            label = f"⬜ {meta.label}"
            summary = "Not started"

        with st.expander(f"{label}: {_md(summary)}", expanded=False):
            if draft:
                st.markdown(_md(draft))
            if locked:
                if st.button("✏️ Reconsider", key=f"unlock_{key}", use_container_width=True):
                    st.session_state._reconsider_field = key
                    st.session_state._reconsider_value = trip_state[key].get("draft", "")
                    st.rerun()

    if has_budget:
        b_data = trip_state["budget"]
        b_draft = b_data.get("draft", "").strip()
        b_locked = bool(b_data.get("locked")) and bool(b_draft)
        if b_locked:
            b_label, b_summary = "✅ Budget", b_draft
        elif b_draft:
            b_label, b_summary = "📝 Budget", b_draft
        else:
            b_label, b_summary = "⬜ Budget", "Not set"
        with st.expander(f"{b_label}: {_md(b_summary)}", expanded=False):
            if b_draft:
                st.markdown(_md(b_draft))
            if b_locked:
                if st.button("🔓 Unlock", key="unlock_budget", use_container_width=True):
                    trip_state["budget"]["locked"] = False
                    st.rerun()

    st.markdown("")
    dest_locked = bool(trip_state.get("destination", {}).get("locked")) and bool(trip_state.get("destination", {}).get("draft"))

    if dest_locked:
        pack_label = "🔄 Regenerate Packing List" if st.session_state.get("packing_list") else "🎒 Generate Packing List"
        if st.button(pack_label, use_container_width=True):
            with st.spinner("Building your packing list…"):
                try:
                    st.session_state.packing_list = _generate_packing_list(
                        st.session_state.trip_state,
                        st.session_state.user_context,
                    )
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))

        if st.session_state.get("packing_list"):
            st.markdown("**🎒 Packing List**")
            for cat in st.session_state.packing_list:
                with st.expander(cat["name"], expanded=False):
                    for item in cat.get("items", []):
                        st.markdown(f"- {item}")

    if locked_done == total:
        btn_label = "🔄 Regenerate Itinerary" if st.session_state.get("itinerary") else "✨ Generate Itinerary"
        if st.button(btn_label, use_container_width=True, type="primary"):
            with st.spinner("Building your itinerary…"):
                try:
                    st.session_state.itinerary = _generate_itinerary(
                        st.session_state.trip_state,
                        st.session_state.user_context,
                    )
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))

        try:
            pdf_bytes = build_itinerary_pdf(
                trip_state, st.session_state.user_context, st.session_state.messages,
                itinerary=st.session_state.get("itinerary"),
                packing_list=st.session_state.get("packing_list"),
            )
            dest_name = (trip_state.get("destination") or {}).get("draft", "trip").strip()
            safe_name = "".join(c if c.isalnum() or c in " -_" else "_" for c in dest_name).strip()
            st.download_button(
                label="📄 Download Itinerary PDF",
                data=pdf_bytes,
                file_name=f"{safe_name}_itinerary.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="primary",
            )
        except Exception as e:
            st.error(f"PDF generation failed: {e}")

    if st.button("🧪 Fill test data", type="secondary", use_container_width=True):
        st.session_state.trip_state = {
            "destination":    {"draft": "Tokyo, Japan",                       "locked": True},
            "transportation": {"draft": "Emirates via Dubai, return flight",   "locked": True},
            "accommodation":  {"draft": "Park Hyatt Tokyo, Shinjuku",          "locked": True},
            "sightseeing":    {"draft": "Shibuya, Senso-ji, teamLab, Akihabara, day trip to Nikko", "locked": True},
        }
        st.session_state.user_context["trip_type"] = "Leisure"
        st.session_state.user_context["trip_dates"] = {"departure_date": "2026-08-10", "return_date": "2026-08-17"}
        st.session_state.user_context["traveler_count"] = {"adults": 2, "children": 0}
        st.session_state.user_context["visa_info"] = "Most nationalities can enter Japan visa-free for up to 90 days. Passport must be valid for the duration of stay. No vaccinations required."
        st.session_state.itinerary = None
        st.session_state.packing_list = None
        st.rerun()

    if st.button("Reset trip", type="secondary", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! Tell me what kind of trip you want, and we’ll capture details step by step.",
            }
        ]
        st.session_state.trip_state = {
            "destination": {"draft": "", "locked": False},
            "transportation": {"draft": "", "locked": False},
            "accommodation": {"draft": "", "locked": False},
            "sightseeing": {"draft": "", "locked": False},
        }
        st.session_state.itinerary = None
        st.session_state.packing_list = None
        st.session_state.pop("_reconsider_field", None)
        st.session_state.pop("_reconsider_value", None)
        st.session_state.user_context["budget_opt_in"] = None
        st.session_state.user_context["trip_dates"] = None
        st.rerun()


_TYPING_INDICATOR = """
<div style="display:flex;gap:5px;align-items:center;padding:6px 2px;">
  <span style="width:7px;height:7px;border-radius:50%;background:#a8cdff;
               animation:_ti 1.4s infinite 0s;display:inline-block;"></span>
  <span style="width:7px;height:7px;border-radius:50%;background:#a8cdff;
               animation:_ti 1.4s infinite 0.2s;display:inline-block;"></span>
  <span style="width:7px;height:7px;border-radius:50%;background:#a8cdff;
               animation:_ti 1.4s infinite 0.4s;display:inline-block;"></span>
</div>
<style>
@keyframes _ti {
  0%, 80%, 100% { opacity: 0.15; transform: scale(0.8); }
  40%           { opacity: 1;    transform: scale(1.1); }
}
</style>
"""

_ITINERARY_CSS = """
<style>
#itinerary-strip {
    border-top: 1px solid rgba(255,255,255,0.08);
    padding: 12px 0 80px 0;
}
.day-card {
    background: #28292e;
    border: 1.5px solid rgba(255,255,255,0.55);
    border-radius: 10px;
    padding: 18px 20px 14px 20px;
    margin-bottom: 14px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.35);
}
.day-meta {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8a96b0;
    margin-bottom: 2px;
}
.day-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #a8cdff;
    margin-bottom: 10px;
    line-height: 1.3;
}
.day-activities {
    list-style: none;
    padding: 0;
    margin: 0 0 10px 0;
}
.day-activities li {
    padding: 3px 0 3px 14px;
    color: #c9d1e0;
    font-size: 0.88rem;
    position: relative;
}
.day-activities li::before {
    content: "•";
    color: #a8cdff;
    position: absolute;
    left: 0;
}
.day-notes {
    font-style: italic;
    color: #8a96b0;
    font-size: 0.80rem;
    border-top: 1px solid rgba(255,255,255,0.08);
    padding-top: 8px;
    margin-top: 4px;
}
</style>
"""


def _day_card_html(day: dict) -> str:
    num  = day.get("day_number", "")
    dt   = day.get("date", "")
    title = day.get("title", "")
    acts  = day.get("activities", [])
    notes = day.get("notes", "")

    meta = f"Day {num}"
    if dt:
        try:
            meta += " · " + date.fromisoformat(dt).strftime("%b %d")
        except Exception:
            meta += f" · {dt}"

    acts_html = "".join(f"<li>{a}</li>" for a in acts)
    notes_html = f'<div class="day-notes">💡 {notes}</div>' if notes else ""

    return (
        f'<div class="day-card" style="min-width:220px;max-width:220px;flex-shrink:0;">'
        f'<div class="day-meta">{meta}</div>'
        f'<div class="day-title">{title}</div>'
        f'<ul class="day-activities">{acts_html}</ul>'
        f'{notes_html}'
        f'</div>'
    )


def _render_itinerary(days: List[dict]) -> None:
    st.markdown(_ITINERARY_CSS, unsafe_allow_html=True)
    cards_html = "".join(_day_card_html(day) for day in days)
    st.markdown(
        f"""
        <div id="itinerary-strip">
            <p style="margin:0 0 8px 0;font-size:0.72rem;font-weight:700;letter-spacing:0.08em;
                      text-transform:uppercase;color:rgba(255,255,255,0.35);">
                Day-by-Day Itinerary
            </p>
            <div style="display:flex;flex-direction:row;overflow-x:auto;gap:14px;padding-bottom:6px;">
                {cards_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _show_setup_screen() -> None:
    missing = []
    if OpenAI is None:
        missing.append("`openai` package not installed — run `pip install openai`")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        missing.append("`OPENAI_API_KEY` is not set in `.env`")

    if not missing:
        return

    st.error("### Setup required")
    st.markdown("The app cannot start because the following are missing:")
    for item in missing:
        st.markdown(f"- {item}")
    st.markdown("""
**To fix:**
1. Copy `.env.example` to `.env`
2. Fill in your `OPENAI_API_KEY`
3. Restart the app with `streamlit run app.py`
""")
    st.info("Optional: add `RAPIDAPI_API_KEY` for flight prices, `AVIATIONSTACK_API_KEY` as fallback.")
    st.stop()


def main() -> None:
    st.set_page_config(page_title="GlobeTrek AI", page_icon="✈️", layout="wide")
    _show_setup_screen()
    _init_state()
    _update_now_context()

    st.markdown("""
    <style>
    /* ── Font ── */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* ── Primary button: teal accent instead of default red ── */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #0ea5e9 0%, #0369a1 100%) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* ── Secondary buttons: rounded, subtle border ── */
    div.stButton > button:not([kind="primary"]) {
        border-radius: 8px !important;
    }

    /* ── Progress bar: teal gradient ── */
    div[role="progressbar"] > div {
        background: linear-gradient(90deg, #0ea5e9, #38bdf8) !important;
        border-radius: 4px !important;
    }

    /* ── Sidebar heading accent ── */
    [data-testid="stSidebar"] h3 {
        color: #38bdf8;
    }

    /* ── Chat input: rounded ── */
    [data-testid="stChatInput"] textarea {
        border-radius: 12px !important;
    }

    @media (max-width: 768px) {
        [data-testid="stColumn"] {
            width: 100% !important;
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .day-card {
            min-width: 175px !important;
            max-width: 175px !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    left, right = st.columns([3, 1], gap="large")

    with left:
        st.markdown("# ✈️ GlobeTrek AI")
        st.caption("Your AI travel companion — plan your trip through conversation.")

        if st.session_state.get("itinerary"):
            with st.container(height=450):
                _render_chat(st.session_state.messages)
        else:
            _render_chat(st.session_state.messages)

        if st.session_state.pop("_scroll_to_bottom", False):
            import streamlit.components.v1 as components
            components.html("""<script>
            (function() {
                function scroll() {
                    try {
                        var doc = window.parent.document;
                        var msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
                        if (msgs.length) msgs[msgs.length - 1].scrollIntoView({behavior: 'smooth', block: 'end'});
                    } catch(e) {}
                }
                scroll(); setTimeout(scroll, 200);
            })();
            </script>""", height=0)

        if st.session_state.get("_tc_sidebar_changed"):
            _tc_new = st.session_state.pop("_tc_sidebar_changed")
            _tc_a, _tc_c = _tc_new["adults"], _tc_new["children"]
            _tc_msg = f"[Traveler count updated via sidebar: {_tc_a} adult(s), {_tc_c} child(ren)]"
            st.session_state.messages.append({"role": "user", "content": _tc_msg})
            with st.chat_message("assistant"):
                _tc_box = st.empty()
                _tc_box.markdown(_TYPING_INDICATOR, unsafe_allow_html=True)
            try:
                _tc_reply, _tc_updates, _tc_meta = _call_llm(
                    st.session_state.messages, st.session_state.trip_state, stream_placeholder=_tc_box
                )
                _apply_backend_lock(st.session_state.trip_state, _tc_updates)
                st.session_state.messages.append({"role": "assistant", "content": _tc_reply})
            except Exception as _e:
                _tc_box.markdown(f"Something went wrong: {_e}")
            st.rerun()

        if st.session_state.get("_dates_sidebar_changed"):
            _dc_new = st.session_state.pop("_dates_sidebar_changed")
            _dc_dep = _dc_new.get("departure_date")
            _dc_ret = _dc_new.get("return_date")
            # Commit the user-picked dates to trip_dates now.
            st.session_state.user_context["trip_dates"] = {"departure_date": _dc_dep, "return_date": _dc_ret}
            _dc_msg = f"[Travel dates updated via sidebar: departure {_dc_dep or 'not set'}, return {_dc_ret or 'not set'}]"
            st.session_state.messages.append({"role": "user", "content": _dc_msg})
            with st.chat_message("assistant"):
                _dc_box = st.empty()
                _dc_box.markdown(_TYPING_INDICATOR, unsafe_allow_html=True)
            try:
                _dc_reply, _dc_updates, _dc_meta = _call_llm(
                    st.session_state.messages, st.session_state.trip_state, stream_placeholder=_dc_box
                )
                _apply_backend_lock(st.session_state.trip_state, _dc_updates)
                st.session_state.messages.append({"role": "assistant", "content": _dc_reply})
            except Exception as _e:
                _dc_box.markdown(f"Something went wrong: {_e}")
            st.rerun()

        if st.session_state.get("_reconsider_field"):
            _field = st.session_state.pop("_reconsider_field")
            _val = st.session_state.pop("_reconsider_value", "")
            st.session_state.trip_state[_field]["locked"] = False
            _rmsg = f"I want to reconsider my {_field} choice (currently: {_val}). What would you suggest?"
            st.session_state.messages.append({"role": "user", "content": _rmsg})
            with st.chat_message("user"):
                st.markdown(_rmsg)
            with st.chat_message("assistant"):
                _rbox = st.empty()
                _rbox.markdown(_TYPING_INDICATOR, unsafe_allow_html=True)
            try:
                _rreply, _rtripdates, _rmeta = _call_llm(
                    st.session_state.messages, st.session_state.trip_state, stream_placeholder=_rbox
                )
                _rbopt = _rmeta.get("budget_opt_in")
                if _rbopt is True:
                    st.session_state.user_context["budget_opt_in"] = True
                    if "budget" not in st.session_state.trip_state:
                        st.session_state.trip_state["budget"] = {"draft": "", "locked": False}
                elif _rbopt is False:
                    st.session_state.user_context["budget_opt_in"] = False
                _apply_backend_lock(st.session_state.trip_state, _rtripdates)
                st.session_state.messages.append({"role": "assistant", "content": _rreply})
            except Exception as _re:
                _rbox.markdown(f"Something went wrong: {_re}")
            st.rerun()

        user_text = st.chat_input("Where to next?")

        # Starter prompts — shown only on a fresh conversation (just the greeting).
        _only_greeting = (
            len(st.session_state.messages) == 1
            and st.session_state.messages[0].get("role") == "assistant"
        )
        if _only_greeting:
            st.markdown("""
<style>
div[data-testid="stButton"].starter-btn > button {
    background: #1e2130;
    border: 1px solid rgba(168,205,255,0.25);
    border-radius: 10px;
    color: #c9d1e0;
    font-size: 0.82rem;
    padding: 10px 14px;
    text-align: left;
    white-space: normal;
    line-height: 1.4;
    height: auto;
    transition: border-color 0.15s, background 0.15s;
}
div[data-testid="stButton"].starter-btn > button:hover {
    border-color: #a8cdff;
    background: #252840;
    color: #ffffff;
}
</style>""", unsafe_allow_html=True)
            _starters = [
                "Plan a 5-day honeymoon in Bali — romantic, luxury, beach vibes.",
                "Business trip to Tokyo next month, 3 nights.",
                "Family holiday to Paris in August, 2 adults and 2 kids.",
                "Solo backpacking through Southeast Asia for 2 weeks — budget travel.",
            ]
            _s_cols = st.columns(2)
            for i, _s in enumerate(_starters):
                with _s_cols[i % 2]:
                    st.markdown('<div class="starter-btn">', unsafe_allow_html=True)
                    if st.button(_s, key=f"starter_{i}", use_container_width=True):
                        st.session_state["_starter_prompt"] = _s
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

        # Handle starter prompt click — treat it like a typed message.
        if st.session_state.get("_starter_prompt"):
            user_text = st.session_state.pop("_starter_prompt")

        if st.session_state.get("itinerary"):
            _render_itinerary(st.session_state.itinerary)

        if user_text:
            # Guard against double-submit: skip if the last message is already
            # this same user text with no assistant reply yet.
            msgs = st.session_state.messages
            if msgs and msgs[-1].get("role") == "user" and msgs[-1].get("content") == user_text:
                st.stop()
            st.session_state.messages.append({"role": "user", "content": user_text})
            _maybe_parse_dates_from_text(user_text)
            _maybe_parse_travelers_from_text(user_text)

            # Lightweight draft pre-fill from "key: value" messages (backend will override/lock).
            updates = _extract_kv_updates(user_text)
            _apply_updates(st.session_state.trip_state, updates)

            # Fetch external context when enough info is known (best effort).
            _maybe_refresh_weather()
            _maybe_refresh_flights()

            with st.chat_message("assistant"):
                stream_box = st.empty()
                stream_box.markdown(_TYPING_INDICATOR, unsafe_allow_html=True)

            try:
                reply, trip_updates, meta = _call_llm(
                    st.session_state.messages,
                    st.session_state.trip_state,
                    stream_placeholder=stream_box,
                )
                budget_opt_in = meta.get("budget_opt_in")
                trip_type = meta.get("trip_type")
                if trip_type:
                    st.session_state.user_context["trip_type"] = trip_type
                visa_info = meta.get("visa_info")
                if visa_info:
                    st.session_state.user_context["visa_info"] = visa_info
                ai_trip_dates = meta.get("trip_dates")
                if ai_trip_dates and isinstance(ai_trip_dates, dict):
                    existing = st.session_state.user_context.get("trip_dates") or {}
                    merged = {
                        "departure_date": ai_trip_dates.get("departure_date") or existing.get("departure_date"),
                        "return_date": ai_trip_dates.get("return_date") or existing.get("return_date"),
                    }
                    if merged["departure_date"] or merged["return_date"]:
                        st.session_state.user_context["trip_dates"] = merged
                        # Clear widget keys so pickers re-init from the new values.
                        st.session_state.pop("dep_date_input", None)
                        st.session_state.pop("ret_date_input", None)
                # Apply budget opt-in before backend lock so budget field exists when needed.
                if budget_opt_in is True:
                    st.session_state.user_context["budget_opt_in"] = True
                    if "budget" not in st.session_state.trip_state:
                        st.session_state.trip_state["budget"] = {"draft": "", "locked": False}
                elif budget_opt_in is False:
                    st.session_state.user_context["budget_opt_in"] = False
                _dest_was_locked = bool((st.session_state.trip_state.get("destination") or {}).get("locked"))
                _apply_backend_lock(st.session_state.trip_state, trip_updates)
                _dest_now_locked = bool((st.session_state.trip_state.get("destination") or {}).get("locked")) and bool((st.session_state.trip_state.get("destination") or {}).get("draft"))
                if _dest_now_locked and not _dest_was_locked and not st.session_state.get("packing_list"):
                    reply += "\n\n💡 *Almost there! Once all trip details are confirmed, I'll generate your full itinerary and packing list automatically.*"
                _locked_now, _total_now = _progress(st.session_state.trip_state)
                if _locked_now == _total_now:
                    if not st.session_state.get("itinerary"):
                        try:
                            st.session_state.itinerary = _generate_itinerary(
                                st.session_state.trip_state, st.session_state.user_context
                            )
                        except Exception:
                            pass
                    if not st.session_state.get("packing_list"):
                        try:
                            st.session_state.packing_list = _generate_packing_list(
                                st.session_state.trip_state, st.session_state.user_context
                            )
                        except Exception:
                            pass
            except Exception as e:
                import traceback as _tb
                msg = str(e)
                etype = type(e).__name__
                if "401" in msg or "invalid_api_key" in msg.lower() or "authentication" in msg.lower():
                    reply = (
                        "I couldn’t authenticate with the OpenAI API. "
                        "Please confirm `OPENAI_API_KEY` is correct in `.env` and restart the app."
                    )
                elif "403" in msg or "PermissionDenied" in etype:
                    reply = (
                        "The OpenAI API returned a permissions error (HTTP 403). "
                        "Please check your account permissions and billing, then restart the app."
                    )
                elif "429" in msg or "quota" in msg.lower() or "rate_limit" in msg.lower() or "RateLimitError" in etype:
                    reply = (
                        "The OpenAI API quota has been exceeded. "
                        "Please top up your OpenAI account and try again."
                    )
                else:
                    reply = (
                        f"Something went wrong while contacting the AI (`{etype}: {msg[:120]}`). "
                        "Please try again."
                    )
                stream_box.markdown(reply)

            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.session_state._scroll_to_bottom = True
            st.rerun()

    with right:
        import streamlit.components.v1 as components
        components.html("""
        <script>
        (function() {
            var doc = window.parent.document;
            var win = window.parent;
            var t, W = 0, R = 8;
            function fix() {
                try {
                    // On mobile: undo fixed positioning, let CSS stack columns.
                    if (win.innerWidth < 768) {
                        if (W > 0) {
                            var mc = doc.querySelectorAll('[data-testid="stColumn"]');
                            if (mc.length >= 2) { mc[1].style.cssText = ''; mc[0].style.paddingRight = ''; }
                            W = 0;
                        }
                        return;
                    }
                    // Streamlit 1.44+ uses data-testid="stColumn" (not "column")
                    // and has no stHorizontalBlock wrapper
                    var allCols = doc.querySelectorAll('[data-testid="stColumn"]');
                    if (allCols.length < 2) return;
                    // First two in document order are the outer left/right columns
                    var leftCol = allCols[0];
                    var rightCol = allCols[1];
                    // Confirm they are siblings (same parent)
                    if (leftCol.parentElement !== rightCol.parentElement) return;
                    if (rightCol.style.position !== 'fixed') {
                        var rr = rightCol.getBoundingClientRect();
                        if (rr.width < 10) { clearTimeout(t); t = setTimeout(fix, 150); return; }
                        W = rr.width;
                        R = Math.max(win.innerWidth - rr.right, 8);
                        var bg = win.getComputedStyle(doc.documentElement).getPropertyValue('--background-color').trim() || '#0e1117';
                        rightCol.style.position = 'fixed';
                        rightCol.style.top = '3.5rem';
                        rightCol.style.right = R + 'px';
                        rightCol.style.width = W + 'px';
                        rightCol.style.overflowY = 'auto';
                        rightCol.style.zIndex = '999';
                        rightCol.style.backgroundColor = bg;
                    }
                    rightCol.style.maxHeight = 'calc(100vh - 4rem)';
                    if (W > 0) leftCol.style.paddingRight = (W + 16) + 'px';
                } catch(e) {}
            }
            fix();
            new MutationObserver(function() { clearTimeout(t); t = setTimeout(fix, 30); })
                .observe(doc.body, {childList: true, subtree: true});
            win.addEventListener('resize', function() { W = 0; clearTimeout(t); t = setTimeout(fix, 80); });
        })();
        </script>
        """, height=0)
        _render_status_panel()

if __name__ == "__main__":
    main()
