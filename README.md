# Mastery

A focused learning surface for **options theory** — interactive drills, payoff diagrams, and a Black-Scholes pricer playground. Built to be used in 10-minute daily sessions to internalize options strategies and Greek behavior.

## What it does

Two tools, both interactive:

### 🎯 Options Drill
Random market scenarios → pick the right strategy from a list → see why the correct choice fits and **why each wrong choice doesn't**. Tracks score and streak.

Three modes:
- **Scenario Quiz** — match strategy to market setup
- **Greeks Quiz** — identify Δ / Θ / V signs per strategy
- **Cheat Sheet** — printable reference of all 12 covered strategies

### 🧪 Black-Scholes Playground
Pure-Python BS implementation with all five Greeks. Adjust spot, strike, time, IV, rate via sliders and watch:
- Price + Greeks update live
- P&L curves now vs at expiration (the gap = theta)
- Greeks across strikes (delta curve, gamma curve, etc.)
- Implied vol solver (Newton-Raphson + bisection fallback)
- Two-leg comparison for spread building

## Why

Options strategies feel abstract until you've drilled them in dozens of contexts. Reading about iron condors gives you the vocabulary; working through 50 scenarios where you have to *pick* an iron condor is what makes them second nature.

This repo is the flashcard + interactive demo equivalent for options. No real trading, no live data, no API keys — pure pedagogy.

## Strategies covered (12)

Long Call · Long Put · Bull Call Spread · Bear Put Spread · Bull Put Spread · Bear Call Spread · Iron Condor · Long Straddle · Long Strangle · Calendar Spread · Covered Call · Cash-Secured Put

## Greeks covered (5)

Delta · Gamma · Theta · Vega · Rho

## Run locally

```bash
git clone https://github.com/<your-username>/mastery.git
cd mastery
pip install -r requirements.txt
streamlit run main.py
```

Open http://localhost:8501 — works on phone browsers too.

## Deploy your own

The simplest path is **Streamlit Community Cloud** (free):

1. Fork this repo
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub
3. Click "New app", point to your fork, set entrypoint to `main.py`
4. Deploy → get a `*.streamlit.app` URL

Optionally restrict viewer access to specific email addresses in the Streamlit Cloud settings.

## Stack

Python 3.9+, Streamlit, NumPy, SciPy, Matplotlib. No external APIs, no databases, no secrets.

## License

MIT — use it, fork it, improve it.
