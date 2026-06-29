import requests

# ISO 4217 currency codes by country name (common cases)
COUNTRY_CURRENCY: dict[str, str] = {
    "United States": "USD", "United Kingdom": "GBP", "Eurozone": "EUR",
    "Germany": "EUR", "France": "EUR", "Italy": "EUR", "Spain": "EUR",
    "Netherlands": "EUR", "Belgium": "EUR", "Portugal": "EUR", "Ireland": "EUR",
    "Austria": "EUR", "Greece": "EUR", "Finland": "EUR",
    "Japan": "JPY", "China": "CNY", "India": "INR", "Australia": "AUD",
    "Canada": "CAD", "Switzerland": "CHF", "Sweden": "SEK", "Norway": "NOK",
    "Denmark": "DKK", "Singapore": "SGD", "Hong Kong": "HKD",
    "South Korea": "KRW", "Brazil": "BRL", "Mexico": "MXN",
    "South Africa": "ZAR", "Russia": "RUB", "Turkey": "TRY",
    "Thailand": "THB", "Indonesia": "IDR", "Malaysia": "MYR",
    "Philippines": "PHP", "New Zealand": "NZD", "United Arab Emirates": "AED",
    "Saudi Arabia": "SAR", "Egypt": "EGP", "Pakistan": "PKR",
    "Bangladesh": "BDT", "Vietnam": "VND", "Argentina": "ARS",
    "Poland": "PLN", "Czech Republic": "CZK", "Hungary": "HUF",
    "Romania": "RON", "Ukraine": "UAH",
}


def country_to_currency(country: str) -> str | None:
    """Return ISO 4217 code for a country name, or None if unknown."""
    return COUNTRY_CURRENCY.get(country)


def get_exchange_rate(from_currency: str, to_currency: str) -> dict:
    """
    Fetch live exchange rate from frankfurter.app (free, no key needed).
    Returns {"from": str, "to": str, "rate": float} or {"error": str}.
    """
    from_c = from_currency.upper().strip()
    to_c = to_currency.upper().strip()
    if from_c == to_c:
        return {"from": from_c, "to": to_c, "rate": 1.0}
    try:
        resp = requests.get(
            "https://api.frankfurter.app/latest",
            params={"from": from_c, "to": to_c},
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json()
        rate = data.get("rates", {}).get(to_c)
        if rate is None:
            return {"error": f"Currency '{to_c}' not found in response"}
        return {"from": from_c, "to": to_c, "rate": round(float(rate), 4)}
    except Exception as exc:
        return {"error": str(exc)}
