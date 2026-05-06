"""Options Drill — daily quiz to internalize options strategies."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategies import STRATEGIES, generate_scenario, explain_unfit


st.set_page_config(page_title="Options Drill", page_icon="🎯", layout="wide")
st.title("Options Drill")
st.caption("Daily reps to make options strategies second nature.")

# ── Session state ────────────────────────────────────────────

if "score" not in st.session_state:
    st.session_state.score = 0
if "attempts" not in st.session_state:
    st.session_state.attempts = 0
if "streak" not in st.session_state:
    st.session_state.streak = 0
if "scenario" not in st.session_state:
    st.session_state.scenario = generate_scenario()
if "answered" not in st.session_state:
    st.session_state.answered = False


# ── Stats bar ────────────────────────────────────────────────

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Score", f"{st.session_state.score}/{st.session_state.attempts}")
with col2:
    pct = (st.session_state.score / st.session_state.attempts * 100) if st.session_state.attempts else 0
    st.metric("Accuracy", f"{pct:.0f}%")
with col3:
    st.metric("Streak", st.session_state.streak)


tab_scenario, tab_payoff, tab_greeks, tab_cheat = st.tabs([
    "🎲 Scenario Quiz", "📈 P&L Diagrams", "Δ Greeks Quiz", "📋 Cheat Sheet"
])


# ── Tab 1: Scenario Quiz ─────────────────────────────────────

with tab_scenario:
    st.subheader("Pick the right structure")
    sc = st.session_state.scenario

    # Display the scenario
    box = f"""
**Ticker:** {sc['ticker']} @ ${sc['spot']}
**IV Rank:** {sc['iv_rank']} ({sc['iv_label']})
**Your view:** {sc['confidence']} {sc['direction']}
**Time horizon:** {sc['time_horizon_days']} days
**Catalyst:** {sc['catalyst']}
"""
    st.info(box)

    # Build candidate choices: include the correct + 4 distractors
    correct = sc["correct_strategies"]
    others = [name for name in STRATEGIES if name not in correct]
    rng = random.Random(hash(str(sc)))
    distractors = rng.sample(others, min(4, len(others)))
    options = correct[:1] + distractors  # show 1 correct + 4 distractors
    rng.shuffle(options)

    pick = st.radio("Best structure for this setup:", options,
                    key=f"pick_{sc['ticker']}_{sc['iv_rank']}")

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Submit", type="primary", disabled=st.session_state.answered):
            st.session_state.attempts += 1
            if pick in correct:
                st.session_state.score += 1
                st.session_state.streak += 1
            else:
                st.session_state.streak = 0
            st.session_state.answered = True
            st.rerun()
    with col2:
        if st.button("Next scenario →"):
            st.session_state.scenario = generate_scenario()
            st.session_state.answered = False
            st.rerun()

    # Feedback
    if st.session_state.answered:
        if pick in correct:
            st.success(f"✅ Correct — **{pick}** is appropriate here.")
        else:
            st.error(f"❌ {pick} doesn't fit. Better choice(s): **{', '.join(correct)}**.")

        # Explain why each correct option fits
        st.divider()
        st.markdown("### ✅ Why this setup calls for these strategies:")
        for name in correct:
            s = STRATEGIES[name]
            st.markdown(f"**{s.name}** — {s.short_desc}")
            st.caption(f"Trigger: _{s.when_to_use}_  |  Greeks: {s.greeks_summary()}")
            st.caption(f"Max profit: {s.max_profit}  |  Max loss: {s.max_loss}")
            st.markdown("")

        # Explain why each non-selected option doesn't fit
        wrong_options = [name for name in options if name not in correct]
        if wrong_options:
            st.divider()
            st.markdown("### ❌ Why the others don't fit:")
            for name in wrong_options:
                s = STRATEGIES[name]
                reason = explain_unfit(name, sc)
                st.markdown(f"**{s.name}** — {s.short_desc}")
                st.caption(f"Why not here: _{reason}_")
                st.caption(f"Greeks: {s.greeks_summary()}  |  Best when: _{s.when_to_use}_")
                st.markdown("")


# ── Tab 2: P&L Diagrams ──────────────────────────────────────

def plot_payoff(strategy_name: str, params: dict, spot_range: tuple[float, float]) -> plt.Figure:
    s = STRATEGIES[strategy_name]
    s_arr = np.linspace(spot_range[0], spot_range[1], 200)
    pnl = s.payoff(s_arr, params)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(s_arr, pnl, linewidth=2, color="#2563eb")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.fill_between(s_arr, 0, pnl, where=(pnl > 0), alpha=0.2, color="green")
    ax.fill_between(s_arr, 0, pnl, where=(pnl < 0), alpha=0.2, color="red")
    ax.set_xlabel("Stock price at expiry")
    ax.set_ylabel("P&L per share ($)")
    ax.set_title(s.name)
    ax.grid(alpha=0.3)
    return fig


with tab_payoff:
    st.subheader("Payoff diagrams — visualize the bet")
    name = st.selectbox("Strategy", list(STRATEGIES.keys()), key="payoff_choice")
    s = STRATEGIES[name]

    st.markdown(f"_{s.short_desc}_")
    st.caption(f"**Use when:** {s.when_to_use}")
    st.caption(f"**Greeks:** {s.greeks_summary()}")

    # Default params per strategy
    spot = 100
    if name in ("Long Call", "Long Put", "Long Straddle"):
        params = {"strike": 100, "premium": 5}
    elif name == "Long Strangle":
        params = {"k_put": 95, "k_call": 105, "premium": 4}
    elif name in ("Bull Call Spread", "Bear Put Spread"):
        params = {"k_low": 95, "k_high": 105, "debit": 4}
    elif name in ("Bull Put Spread", "Bear Call Spread"):
        params = {"k_low": 95, "k_high": 105, "credit": 4}
    elif name == "Iron Condor":
        params = {"k_put_long": 85, "k_put_short": 95,
                  "k_call_short": 105, "k_call_long": 115, "credit": 3}
    elif name == "Calendar Spread":
        params = {"strike": 100, "debit": 3}
    elif name == "Covered Call":
        params = {"entry": 100, "strike": 105, "premium": 3}
    elif name == "Cash-Secured Put":
        params = {"strike": 95, "premium": 3}
    else:
        params = {"strike": 100, "premium": 5}

    fig = plot_payoff(name, params, (spot * 0.7, spot * 1.3))
    st.pyplot(fig)
    plt.close(fig)

    st.caption(f"**Max profit:** {s.max_profit}  |  **Max loss:** {s.max_loss}")


# ── Tab 3: Greeks Quiz ───────────────────────────────────────

if "greeks_strategy" not in st.session_state:
    st.session_state.greeks_strategy = random.choice(list(STRATEGIES.keys()))
if "greeks_answered" not in st.session_state:
    st.session_state.greeks_answered = False

with tab_greeks:
    st.subheader("Greeks Quiz")
    st.caption("Identify the Greeks signature for each strategy.")

    name = st.session_state.greeks_strategy
    s = STRATEGIES[name]
    st.markdown(f"### {s.name}")
    st.caption(s.short_desc)

    col1, col2, col3 = st.columns(3)
    with col1:
        d_pick = st.radio("Delta", ["long", "short", "neutral", "long (capped)"],
                          key="d_pick")
    with col2:
        t_pick = st.radio("Theta", ["positive", "negative", "small"], key="t_pick")
    with col3:
        v_pick = st.radio("Vega", ["long", "short", "small"], key="v_pick")

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Check", type="primary", key="check_greeks", disabled=st.session_state.greeks_answered):
            st.session_state.greeks_answered = True
            st.rerun()
    with col2:
        if st.button("Next →", key="next_greeks"):
            st.session_state.greeks_strategy = random.choice(list(STRATEGIES.keys()))
            st.session_state.greeks_answered = False
            st.rerun()

    if st.session_state.greeks_answered:
        right = []
        if d_pick == s.delta:
            right.append("Δ ✅")
        else:
            right.append(f"Δ ❌ correct: **{s.delta}**")
        if t_pick == s.theta:
            right.append("Θ ✅")
        else:
            right.append(f"Θ ❌ correct: **{s.theta}**")
        if v_pick == s.vega:
            right.append("V ✅")
        else:
            right.append(f"V ❌ correct: **{s.vega}**")
        for r in right:
            st.markdown(f"- {r}")


# ── Tab 4: Cheat Sheet ───────────────────────────────────────

with tab_cheat:
    st.subheader("All-in-one cheat sheet")
    st.caption("Print this and tape it next to your monitor.")

    rows = []
    for name, s in STRATEGIES.items():
        rows.append({
            "Strategy": s.name,
            "When": s.when_to_use,
            "IV": s.iv_bias,
            "Direction": s.direction,
            "Δ": s.delta,
            "Θ": s.theta,
            "V": s.vega,
            "Max profit": s.max_profit,
            "Max loss": s.max_loss,
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("The 5-day plan")
    plan = """
- **Day 1** — Long call/put + debit spreads (basics, capped cost directional)
- **Day 2** — Credit spreads (your bread and butter for SELL_PREMIUM signals)
- **Day 3** — Iron condor (range-bound theta plays)
- **Day 4** — Straddles, strangles, calendar spreads (volatility/event bets)
- **Day 5** — Covered calls + cash-secured puts (the wheel strategy)
- **Day 6+** — Mixed quiz; aim for 80%+ accuracy

Drill 10 minutes a day. Aim for 5 reps per session across all three tabs.
"""
    st.markdown(plan)
