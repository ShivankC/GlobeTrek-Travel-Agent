# AI Travel Recommender

Streamlit travel agent with:

- ChatGPT-style chat (left)
- Progressive trip status / checklist (right)
- OpenAI chat backend with structured `trip_updates`
- Optional context integrations: browser location, weather (Open-Meteo), flights (Amadeus)

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Environment variables

Create a `.env` file (or edit the existing one):

- `OPENAI_API_KEY` (required)
- `OPENAI_MODEL` (optional, default: `gpt-4o-mini`)
- `AMADEUS_CLIENT_ID` / `AMADEUS_CLIENT_SECRET` (optional; enables flight lookup)

## Tips

You can type messages like:

- `destination: Tokyo (7 days)`
- `transportation: Flights + metro`
- `accommodation: 3-star hotel in Shinjuku`
- `sightseeing: Asakusa, Shibuya, Nikko`

These will populate trip items. Items become “locked” when the assistant decides the user has confirmed them.
