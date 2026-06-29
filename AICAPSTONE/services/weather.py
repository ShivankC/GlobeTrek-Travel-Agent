"""Weather forecasting via Open-Meteo (free, no API key)."""

import time
from dataclasses import dataclass
from typing import List, Optional

import requests

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def ttl_ok(last_ts: Optional[float], ttl_seconds: float = 3600) -> bool:
    if last_ts is None:
        return False
    return (time.time() - last_ts) < ttl_seconds


@dataclass
class Place:
    name: str
    lat: float
    lon: float
    country: str


def geocode_open_meteo(query: str, count: int = 1) -> Optional[Place]:
    """Geocode a place name using Open-Meteo's geocoding API."""
    resp = requests.get(
        _GEOCODE_URL,
        params={"name": query, "count": count, "language": "en", "format": "json"},
        timeout=5,
    )
    resp.raise_for_status()
    results = resp.json().get("results")
    if not results:
        return None
    r = results[0]
    return Place(
        name=r.get("name", query),
        lat=r["latitude"],
        lon=r["longitude"],
        country=r.get("country", ""),
    )


def fetch_forecast_open_meteo(
    lat: float, lon: float, timezone: str = "auto"
) -> Optional[dict]:
    """Fetch a 7-day daily forecast from Open-Meteo."""
    resp = requests.get(
        _FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weathercode",
            "timezone": timezone,
            "forecast_days": 7,
        },
        timeout=5,
    )
    resp.raise_for_status()
    return resp.json()


_WMO_CODES = {
    0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow",
    80: "Light showers", 81: "Showers", 82: "Heavy showers",
    95: "Thunderstorm", 96: "Thunderstorm + hail", 99: "Thunderstorm + heavy hail",
}


def summarize_forecast(forecast: dict, days: int = 3) -> Optional[str]:
    """Return a compact human-readable summary of the next *days* days."""
    daily = forecast.get("daily")
    if not daily:
        return None

    dates = daily.get("time", [])[:days]
    highs = daily.get("temperature_2m_max", [])[:days]
    lows = daily.get("temperature_2m_min", [])[:days]
    codes = daily.get("weathercode", [])[:days]
    precip = daily.get("precipitation_sum", [])[:days]

    parts: List[str] = []
    for i, d in enumerate(dates):
        desc = _WMO_CODES.get(codes[i], "Unknown") if i < len(codes) else "?"
        hi = highs[i] if i < len(highs) else "?"
        lo = lows[i] if i < len(lows) else "?"
        rain = precip[i] if i < len(precip) else 0
        rain_str = f", {rain}mm rain" if rain and rain > 0 else ""
        parts.append(f"{d}: {desc} {lo}-{hi}°C{rain_str}")

    return " | ".join(parts) if parts else None
