"""Mastery — options theory learning surface.

Run locally:
    streamlit run main.py

Open the pages from the left sidebar.
"""
import streamlit as st

st.set_page_config(
    page_title="Mastery",
    page_icon="🎓",
    layout="wide",
)

st.title("Mastery")
st.caption("A focused learning surface for options theory — drills, payoff diagrams, Black-Scholes intuition.")

st.markdown("""
Welcome. Pick a tool from the sidebar:

### 🎯 Options Drill
Practice picking the right strategy for a given market scenario. Each round shows you a setup
(IV rank, direction view, time horizon, catalyst) and asks you to pick the appropriate structure
from a list. After you submit, you see **why the right answer fits** and **why each wrong choice doesn't**.

Three modes:
- **Scenario Quiz** — pick the strategy for the setup
- **Greeks Quiz** — identify Δ / Θ / V signs for each strategy
- **Cheat Sheet** — printable reference for all 12 covered strategies

### 🧪 Black-Scholes Pricer
Build intuition for option pricing by adjusting inputs and watching everything respond:

- **Pricer** — sliders for spot, strike, days, IV, rate → live price + all 5 Greeks + dual P&L curve
- **Greeks vs Strike** — see how Δ, Γ, Θ, V change across strikes
- **IV Solver** — input a market price, get the IV that produced it (Newton-Raphson)
- **Two-leg Compare** — build any spread, see net Greeks + combined P&L

---

### Why this exists
Options strategies feel abstract until you've drilled them dozens of times in different contexts.
This is the equivalent of flashcards + interactive demonstrations. Aim for **10 minutes a day**
across the two tools — by end of week, the patterns become intuitive.

### Strategies covered (12)
Long Call, Long Put, Bull Call Spread, Bear Put Spread, Bull Put Spread, Bear Call Spread,
Iron Condor, Long Straddle, Long Strangle, Calendar Spread, Covered Call, Cash-Secured Put.

### Greeks covered (5)
Delta (direction exposure), Gamma (convexity), Theta (time decay), Vega (IV sensitivity),
Rho (rate sensitivity).
""")
