"""PDF itinerary generator using fpdf2."""

from datetime import datetime
from typing import List, Optional
from fpdf import FPDF

try:
    from unidecode import unidecode as _unidecode
    _HAS_UNIDECODE = True
except ImportError:
    _HAS_UNIDECODE = False

# Helvetica only supports latin-1. Map common Unicode chars to ASCII equivalents
# before falling back to unidecode for anything else outside latin-1.
_UNICODE_MAP = str.maketrans({
    # Quotes
    "‘": "'", "’": "'",   # left/right single quotes
    "“": '"', "”": '"',   # left/right double quotes
    "‚": ",", "„": '"',   # low single/double quotes
    # Dashes & punctuation
    "–": "-", "—": "-",   # en dash, em dash
    "…": "...",                # ellipsis
    "•": "-",                  # bullet
    "·": "-",                  # middle dot
    # Symbols
    "°": " deg",              # degree sign
    "®": "(R)",               # registered trademark
    "©": "(C)",               # copyright
    "™": "(TM)",              # trademark
    "±": "+/-",               # plus-minus
    "×": "x",                 # multiplication sign
    "÷": "/",                 # division sign
    # Arrows
    "→": "->", "←": "<-",
    "↑": "^",  "↓": "v",
    # Currency
    "₹": "Rs",                # Indian rupee
    "€": "EUR",               # euro
    "£": "GBP",               # pound
    "¥": "JPY",               # yen
    "₩": "KRW",               # won
    "₺": "TRY",               # Turkish lira
    "₽": "RUB",               # ruble
    "฿": "THB",               # baht
    "¢": "c",                 # cent
    # Travel emoji (common in LLM output)
    "✈": "(flight)",          # airplane
    "❤": "<3",                # heart
    "★": "*",                 # star
    "☆": "*",                 # star outline
    "✓": "ok",                # check mark
    "✗": "x",                 # ballot x
    # Non-breaking space
    " ": " ",
})


def _s(text: str) -> str:
    """Sanitize a string so it is safe for Helvetica (latin-1 only)."""
    if not text:
        return ""
    text = text.translate(_UNICODE_MAP)
    try:
        # Fast path: already all latin-1
        return text.encode("latin-1").decode("latin-1")
    except UnicodeEncodeError:
        pass
    if _HAS_UNIDECODE:
        # Transliterate non-latin-1 chars (Arabic, Hindi, CJK, etc.) to ASCII
        text = _unidecode(text)
        return text.encode("latin-1", errors="replace").decode("latin-1")
    return text.encode("latin-1", errors="replace").decode("latin-1")


_PRIMARY    = (30, 80, 160)   # dark blue - headings
_ACCENT     = (240, 245, 255) # very light blue - section bg
_DARK       = (30, 30, 30)
_MID        = (90, 90, 90)
_LIGHT_LINE = (210, 218, 230)


class _PDF(FPDF):
    def __init__(self, destination: str):
        super().__init__()
        self.destination = destination
        self.set_auto_page_break(auto=True, margin=18)
        self.add_page()

    def header(self):
        self.set_fill_color(*_PRIMARY)
        self.rect(0, 0, 210, 22, "F")
        self.set_font("Helvetica", "B", 15)
        self.set_text_color(255, 255, 255)
        self.set_xy(10, 5)
        self.cell(0, 12, "Trip Itinerary", align="L")
        self.set_font("Helvetica", "", 9)
        self.set_xy(10, 14)
        self.cell(0, 5, f"Generated {datetime.now().strftime('%d %b %Y')}", align="L")
        self.ln(10)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*_MID)
        self.cell(0, 8, f"Page {self.page_no()} - AI Travel Recommender", align="C")

    def section_title(self, title: str):
        self.ln(4)
        self.set_fill_color(*_ACCENT)
        self.set_draw_color(*_LIGHT_LINE)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*_PRIMARY)
        self.cell(0, 9, _s(f"  {title}"), border="B", fill=True, ln=True)
        self.set_text_color(*_DARK)
        self.ln(2)

    def kv_row(self, key: str, value: str):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*_MID)
        self.cell(42, 7, _s(key.upper()), ln=False)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*_DARK)
        self.multi_cell(148, 7, _s(value or "-"))

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*_DARK)
        self.multi_cell(0, 6, _s(text))
        self.ln(1)


def build_itinerary_pdf(
    trip_state: dict,
    user_context: dict,
    messages: List[dict],
    itinerary: Optional[List[dict]] = None,
    packing_list: Optional[List[dict]] = None,
) -> bytes:
    """Build a styled PDF itinerary and return it as bytes."""
    dest_name = (trip_state.get("destination") or {}).get("draft", "Your Trip")
    pdf = _PDF(destination=dest_name)

    # Hero line
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*_PRIMARY)
    pdf.ln(2)
    pdf.cell(0, 12, _s(dest_name or "Trip Itinerary"), ln=True)
    pdf.set_draw_color(*_PRIMARY)
    pdf.set_line_width(0.6)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    # Section 1: Trip Summary
    pdf.section_title("Trip Summary")
    field_labels = {
        "destination":    "Destination",
        "transportation": "Transportation",
        "accommodation":  "Accommodation",
        "sightseeing":    "Sightseeing",
    }
    for key, label in field_labels.items():
        state = trip_state.get(key) or {}
        draft = state.get("draft", "").strip()
        locked = bool(state.get("locked")) and bool(draft)
        status = "[confirmed]" if locked else ("draft" if draft else "-")
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*_MID)
        pdf.cell(42, 7, label.upper(), ln=False)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_DARK)
        pdf.cell(110, 7, _s(draft or "Not set"), ln=False)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(0, 140, 60) if locked else pdf.set_text_color(*_MID)
        pdf.cell(0, 7, _s(status), ln=True)
    # Optional budget row
    budget_state = trip_state.get("budget") or {}
    budget_draft = budget_state.get("draft", "").strip()
    if budget_draft:
        budget_locked = bool(budget_state.get("locked")) and bool(budget_draft)
        budget_status = "[confirmed]" if budget_locked else "draft"
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*_MID)
        pdf.cell(42, 7, "BUDGET", ln=False)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_DARK)
        pdf.cell(110, 7, _s(budget_draft), ln=False)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(0, 140, 60) if budget_locked else pdf.set_text_color(*_MID)
        pdf.cell(0, 7, _s(budget_status), ln=True)
    pdf.set_text_color(*_DARK)

    # Traveler count row
    tc = user_context.get("traveler_count") or {}
    adults = int(tc.get("adults", 1))
    children = int(tc.get("children", 0))
    tc_str = f"{adults} adult{'s' if adults != 1 else ''}"
    if children:
        tc_str += f", {children} child{'ren' if children != 1 else ''}"
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*_MID)
    pdf.cell(42, 7, "TRAVELERS", ln=False)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*_DARK)
    pdf.cell(0, 7, _s(tc_str), ln=True)

    # Trip type row
    trip_type = (user_context.get("trip_type") or "").strip()
    if trip_type:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*_MID)
        pdf.cell(42, 7, "TRIP TYPE", ln=False)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_DARK)
        pdf.cell(0, 7, _s(trip_type), ln=True)

    # Exchange rate row
    er = user_context.get("exchange_rate_info") or {}
    if er.get("from") and er.get("to") and er.get("rate") is not None:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*_MID)
        pdf.cell(42, 7, "EXCHANGE RATE", ln=False)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_DARK)
        pdf.cell(0, 7, _s(f"1 {er['from']} = {er['rate']} {er['to']}"), ln=True)

    pdf.set_text_color(*_DARK)

    # Section 2: Travel Dates
    trip_dates = user_context.get("trip_dates") or {}
    dep = trip_dates.get("departure_date")
    ret = trip_dates.get("return_date")
    if dep or ret:
        pdf.section_title("Travel Dates")
        if dep:
            pdf.kv_row("Departure", dep)
        if ret:
            pdf.kv_row("Return", ret)

    # Section 3: Weather
    weather = user_context.get("weather_summary", "").strip() if user_context.get("weather_summary") else ""
    if weather:
        pdf.section_title("Weather Forecast")
        pdf.body_text(weather)

    # Section 4: Visa & Entry Requirements
    visa_info = user_context.get("visa_info", "").strip() if user_context.get("visa_info") else ""
    if visa_info:
        pdf.section_title("Visa & Entry Requirements")
        pdf.body_text(visa_info)

    # Section 5: Flights
    flight_summary = user_context.get("flight_summary", "").strip() if user_context.get("flight_summary") else ""
    if flight_summary:
        pdf.section_title("Flight Options")
        pdf.body_text(flight_summary)

    # Section 6: Day-by-Day Itinerary (optional)
    if itinerary:
        pdf.section_title("Day-by-Day Itinerary")
        for day in itinerary:
            num   = day.get("day_number", "")
            dt    = day.get("date", "")
            title = _s(day.get("title", ""))
            acts  = day.get("activities", [])
            notes_text = _s(day.get("notes", ""))

            day_label = f"Day {num}"
            if dt:
                day_label += f"  -  {dt}"
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(*_PRIMARY)
            pdf.multi_cell(0, 7, _s(f"{day_label}: {title}"))
            pdf.set_text_color(*_DARK)
            pdf.set_font("Helvetica", "", 9)
            for act in acts:
                pdf.set_x(pdf.l_margin + 6)
                pdf.multi_cell(0, 6, _s(f"- {act}"))
            if notes_text:
                pdf.set_font("Helvetica", "I", 8)
                pdf.set_text_color(*_MID)
                pdf.set_x(pdf.l_margin + 6)
                pdf.multi_cell(0, 5, _s(f"Tip: {notes_text}"))
                pdf.set_text_color(*_DARK)
            pdf.ln(2)

    # Section 7: Packing List (optional)
    if packing_list:
        pdf.section_title("Packing List")
        for cat in packing_list:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(*_PRIMARY)
            pdf.cell(0, 7, _s(cat.get("name", "")), ln=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*_DARK)
            for item in cat.get("items", []):
                pdf.set_x(pdf.l_margin + 4)
                pdf.multi_cell(0, 6, _s(f"- {item}"))
            pdf.ln(1)

    return bytes(pdf.output())
