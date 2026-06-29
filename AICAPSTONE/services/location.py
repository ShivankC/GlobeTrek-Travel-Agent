"""Reverse-geocoding via OpenStreetMap Nominatim (no API key required)."""

import time
from typing import Optional

import requests

_NOMINATIM_REVERSE = "https://nominatim.openstreetmap.org/reverse"


def ttl_ok(last_ts: Optional[float], ttl_seconds: float = 3600) -> bool:
    """Return True if *last_ts* is recent enough (within *ttl_seconds*)."""
    if last_ts is None:
        return False
    return (time.time() - last_ts) < ttl_seconds


def reverse_geocode_osm(lat: float, lon: float) -> Optional[dict]:
    """
    Reverse-geocode (lat, lon) via Nominatim.
    Returns {"city": "...", "country": "..."} or None.
    """
    resp = requests.get(
        _NOMINATIM_REVERSE,
        params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 10},
        headers={"User-Agent": "GlobTrek/1.0"},
        timeout=5,
    )
    resp.raise_for_status()
    data = resp.json()
    address = data.get("address", {})
    city = address.get("city") or address.get("town") or address.get("village")
    country = address.get("country")
    if not city and not country:
        return None
    return {"city": city, "country": country}
