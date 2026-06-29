"""Flight search helpers.

Two data sources:
- Flight Fare Search (RapidAPI): used by the LLM tool — returns real prices, future dates.
  Set RAPIDAPI_API_KEY in .env.
- AviationStack (free tier): used for the sidebar real-time summary — returns live
  scheduled flights without date filtering. Set AVIATIONSTACK_API_KEY in .env.
"""

import os
import re
from typing import List, Optional

import requests

_AVIATIONSTACK_URL = "http://api.aviationstack.com/v1/flights"
_FARE_SEARCH_URL = "https://flight-fare-search.p.rapidapi.com/v2/flights/"


def _get_api_key() -> Optional[str]:
    key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()
    return key if key else None


def search_flights(
    dep_iata: Optional[str] = None,
    arr_iata: Optional[str] = None,
    flight_date: Optional[str] = None,
    limit: int = 5,
) -> List[dict]:
    """Search AviationStack for flights on a route.

    Tries with flight_date first; if the API returns 403 (free-tier restriction)
    it retries without the date and returns currently scheduled flights instead.
    """
    api_key = _get_api_key()
    if not api_key:
        return []

    params: dict = {
        "access_key": api_key,
        "limit": min(limit, 100),
    }
    if dep_iata:
        params["dep_iata"] = dep_iata.upper()
    if arr_iata:
        params["arr_iata"] = arr_iata.upper()

    if flight_date:
        params["flight_date"] = flight_date
        try:
            resp = requests.get(_AVIATIONSTACK_URL, params=params, timeout=15)
            if resp.status_code == 403:
                params.pop("flight_date")
            else:
                resp.raise_for_status()
                payload = resp.json()
                if not payload.get("error") and payload.get("data"):
                    return payload["data"]
                params.pop("flight_date")
        except requests.HTTPError:
            params.pop("flight_date", None)

    try:
        resp = requests.get(_AVIATIONSTACK_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("error"):
            return []
        return payload.get("data", [])
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Flight Fare Search (RapidAPI) — returns real prices and future-date results
# ---------------------------------------------------------------------------

def search_flights_with_price(
    dep_iata: str,
    arr_iata: str,
    flight_date: str,
    adults: int = 1,
    limit: int = 6,
) -> List[dict]:
    """Query Flight Fare Search on RapidAPI. Returns top results sorted by price."""
    api_key = os.getenv("RAPIDAPI_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        resp = requests.get(
            _FARE_SEARCH_URL,
            headers={
                "x-rapidapi-key": api_key,
                "x-rapidapi-host": "flight-fare-search.p.rapidapi.com",
            },
            params={
                "from": dep_iata.upper(),
                "to": arr_iata.upper(),
                "date": flight_date,
                "adult": str(max(1, adults)),
                "type": "1",       # one-way
                "currency": "USD",
            },
            timeout=45,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return _top_fare_results(results, limit)
    except Exception:
        return []


def _top_fare_results(results: List[dict], limit: int) -> List[dict]:
    """Sort raw fare results by total price and return the cheapest *limit* entries."""
    def price_key(r):
        return (r.get("totals") or {}).get("total") or 999_999

    return sorted(results, key=price_key)[:limit]


def format_fare_results(results: List[dict]) -> List[dict]:
    """Parse Flight Fare Search results into flat, LLM-friendly dicts."""
    parsed = []
    for r in results:
        totals = r.get("totals") or {}
        total_price = totals.get("total")
        dep = r.get("departureAirport") or {}
        arr = r.get("arrivalAirport") or {}

        dep_time = dep.get("time", "?")
        arr_time = arr.get("time", "?")
        if isinstance(dep_time, str) and "T" in dep_time:
            dep_time = dep_time.split("T")[1][:5]
        if isinstance(arr_time, str) and "T" in arr_time:
            arr_time = arr_time.split("T")[1][:5]

        stops_text = r.get("stops", "")
        if not stops_text or re.search(r"direct|non.?stop", stops_text, re.I):
            stops = 0
        else:
            m = re.search(r"\d+", stops_text)
            stops = int(m.group()) if m else 1

        parsed.append({
            "airline": r.get("flight_name", "?"),
            "flight_number": r.get("flight_code", "?").replace("-", ""),
            "departure_airport": dep.get("code", "?"),
            "departure_city": dep.get("city", ""),
            "departure_time": dep_time,
            "arrival_airport": arr.get("code", "?"),
            "arrival_city": arr.get("city", ""),
            "arrival_time": arr_time,
            "stops": stops,
            "duration": (r.get("duration") or {}).get("text", "?"),
            "price_usd": round(total_price, 2) if total_price else None,
            "price_display": f"${total_price:.2f}" if total_price else "N/A",
            "cabin_baggage_kg": ((r.get("baggage") or {}).get("cabin") or {}).get("allowance"),
        })
    return parsed


def format_flight_offers(flights: List[dict]) -> List[dict]:
    """Parse AviationStack flight dicts into flat, LLM-friendly dicts."""
    results = []
    for f in flights:
        airline = f.get("airline") or {}
        flight_info = f.get("flight") or {}
        dep = f.get("departure") or {}
        arr = f.get("arrival") or {}

        dep_time = dep.get("scheduled", "?")
        arr_time = arr.get("scheduled", "?")
        if isinstance(dep_time, str) and "T" in dep_time:
            dep_time = dep_time.split("T")[1][:5]
        if isinstance(arr_time, str) and "T" in arr_time:
            arr_time = arr_time.split("T")[1][:5]

        results.append({
            "airline": airline.get("name", "Unknown"),
            "flight_number": flight_info.get("iata", "?"),
            "departure_airport": dep.get("iata", "?"),
            "departure_time": dep_time,
            "departure_terminal": dep.get("terminal"),
            "departure_gate": dep.get("gate"),
            "arrival_airport": arr.get("iata", "?"),
            "arrival_time": arr_time,
            "arrival_terminal": arr.get("terminal"),
            "arrival_gate": arr.get("gate"),
            "status": f.get("flight_status", ""),
        })
    return results


def summarize_flights(flights: List[dict]) -> Optional[str]:
    """Return a compact human-readable sidebar summary of flight results."""
    if not flights:
        return None

    parts: List[str] = []
    for i, f in enumerate(flights[:5], 1):
        airline = (f.get("airline") or {}).get("name", "?")
        flight_num = (f.get("flight") or {}).get("iata", "?")
        dep = f.get("departure") or {}
        arr = f.get("arrival") or {}
        dep_time = dep.get("scheduled", "?")
        arr_time = arr.get("scheduled", "?")

        if isinstance(dep_time, str) and "T" in dep_time:
            dep_time = dep_time.split("T")[1][:5]
        if isinstance(arr_time, str) and "T" in arr_time:
            arr_time = arr_time.split("T")[1][:5]

        status = (f.get("flight_status") or "").capitalize()
        parts.append(
            f"#{i}: {airline} {flight_num} | "
            f"{dep.get('iata','?')} {dep_time}→{arr.get('iata','?')} {arr_time} | {status}"
        )

    return " | ".join(parts) if parts else None
