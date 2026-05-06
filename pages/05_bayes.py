"""Bayesian Updater — start with a prior, layer in evidence, watch belief update."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from prob_stats import bayes_update, bayes_chain


st.set_page_config(page_title="Bayes", page_icon="🧮", layout="wide")
st.title("🧮 Bayesian Updater")
st.caption("Start with a prior. Add evidence. Watch your belief update — the right way.")


tab_calc, tab_scenarios, tab_intuition = st.tabs([
    "🧮 Build Your Own", "📚 Trading Scenarios", "💡 Why this matters"
])


# ── Tab 1: Build your own update ─────────────────────────────

with tab_calc:
    st.subheader("Custom belief-update")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### Prior")
        prior = st.slider("My prior probability the hypothesis is true", 0.01, 0.99, 0.30, step=0.01)
        st.caption(f"Prior odds: **{prior/(1-prior):.2f}:1**")

    with col2:
        st.markdown("### Add evidence (likelihood ratios)")
        st.caption("LR = P(evidence | hypothesis true) / P(evidence | hypothesis false). LR > 1 → supports hypothesis. LR < 1 → against.")

        n_evidence = st.slider("Number of evidence pieces", 1, 5, 2, key="n_ev")
        evidence_list = []
        for i in range(n_evidence):
            cols = st.columns([3, 1])
            with cols[0]:
                desc = st.text_input(f"Evidence #{i+1} description",
                                       value=f"Evidence #{i+1}",
                                       key=f"ev_d{i}")
            with cols[1]:
                lr = st.number_input(f"LR for #{i+1}",
                                       min_value=0.01, max_value=100.0,
                                       value=2.0, step=0.5, key=f"ev_lr{i}",
                                       help="LR > 1 supports H. LR = 2 means 'twice as likely under H'.")
            evidence_list.append((desc, lr))

    # Compute updates
    chain = bayes_chain(prior, [lr for _, lr in evidence_list])

    st.divider()
    st.markdown("### Posterior chain")

    rows = [{"Step": "Prior", "Description": "Starting belief", "LR": "—",
             "Probability": f"{chain[0]*100:.2f}%", "Δ": "—"}]
    for i, (desc, lr) in enumerate(evidence_list):
        delta = chain[i+1] - chain[i]
        sign = "+" if delta > 0 else ""
        rows.append({
            "Step": f"After #{i+1}",
            "Description": desc,
            "LR": f"{lr:.2f}",
            "Probability": f"{chain[i+1]*100:.2f}%",
            "Δ": f"{sign}{delta*100:.2f} pp",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Plot belief trajectory
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(chain)), [c * 100 for c in chain], marker="o", linewidth=2,
           color="#2563eb", markersize=8)
    ax.set_xticks(range(len(chain)))
    labels = ["Prior"] + [f"Ev {i+1}" for i in range(len(evidence_list))]
    ax.set_xticklabels(labels)
    ax.axhline(50, color="gray", linewidth=0.5, linestyle=":")
    ax.set_ylim(0, 100)
    ax.set_ylabel("P(hypothesis is true) (%)")
    ax.set_title("Belief trajectory — each step updates the prior with new evidence")
    ax.grid(alpha=0.3)
    for i, c in enumerate(chain):
        ax.annotate(f"{c*100:.1f}%", (i, c*100),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ── Tab 2: Pre-built trading scenarios ───────────────────────

with tab_scenarios:
    st.subheader("Pre-built trading scenarios")
    st.caption("Walk through realistic Bayesian updates traders face.")

    scenario = st.selectbox(
        "Pick a scenario",
        [
            "Will NVDA beat earnings?",
            "Is this strategy backtest a real edge?",
            "Did I just catch a top?",
        ],
    )

    if scenario == "Will NVDA beat earnings?":
        st.markdown("""
**Setup:** You're considering whether NVDA will beat earnings consensus next week.

- **Prior:** Historical beat rate for mega-cap tech is ~70% (positive surprises are the norm)
- **Evidence 1:** Other hyperscalers (MSFT, GOOG) just reported strong AI capex guidance (LR 2.0 — moderately supports beat thesis)
- **Evidence 2:** NVDA's CEO sold $200M of personal stock last week (LR 0.6 — weak negative signal)
- **Evidence 3:** Whisper number is $0.10 above consensus (LR 1.5 — modest support)
""")
        prior_v = 0.70
        evs = [
            ("Hyperscaler capex strong", 2.0),
            ("CEO insider sales", 0.6),
            ("Whisper above consensus", 1.5),
        ]

    elif scenario == "Is this strategy backtest a real edge?":
        st.markdown("""
**Setup:** You backtested a strategy. Is the apparent edge real?

- **Prior:** ~10% of backtested strategies have real edge (the rest are noise/overfitting)
- **Evidence 1:** It worked on 200+ trades (LR 1.5 — modest support, sample size helps)
- **Evidence 2:** It's based on a clear economic thesis (LR 2.0 — supports realness)
- **Evidence 3:** It used 3 free parameters tuned to the data (LR 0.4 — overfitting risk)
- **Evidence 4:** It works similarly across 4 different market regimes (LR 3.0 — strong support)
""")
        prior_v = 0.10
        evs = [
            ("200+ trade sample", 1.5),
            ("Clear economic thesis", 2.0),
            ("3 tuned parameters", 0.4),
            ("Robust across regimes", 3.0),
        ]

    else:  # Did I catch a top?
        st.markdown("""
**Setup:** You just shorted at what feels like the top. Are you right?

- **Prior:** P(any random short captures the actual top) ≈ 5% (most are early/late)
- **Evidence 1:** RSI is at 85 — extreme overbought (LR 1.5)
- **Evidence 2:** VIX hit a 1-year low this week (LR 1.3 — complacency signal)
- **Evidence 3:** Insider selling has accelerated (LR 1.5)
- **Evidence 4:** But: Fed just cut rates (LR 0.6 — supports continued rally)
""")
        prior_v = 0.05
        evs = [
            ("Extreme RSI", 1.5),
            ("VIX 1-year low", 1.3),
            ("Insider selling up", 1.5),
            ("Fed just cut", 0.6),
        ]

    # Run the chain
    chain = bayes_chain(prior_v, [lr for _, lr in evs])
    rows = [{"Step": "Prior", "Description": "—", "LR": "—",
             "Probability": f"{chain[0]*100:.2f}%"}]
    for i, (desc, lr) in enumerate(evs):
        rows.append({
            "Step": f"After #{i+1}",
            "Description": desc,
            "LR": f"{lr:.2f}",
            "Probability": f"{chain[i+1]*100:.2f}%",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(range(len(chain)), [c*100 for c in chain], marker="o", linewidth=2, color="#2563eb")
    ax.set_xticks(range(len(chain)))
    ax.set_xticklabels(["Prior"] + [f"Ev{i+1}" for i in range(len(evs))])
    ax.axhline(50, color="gray", linewidth=0.5, linestyle=":")
    ax.set_ylim(0, 100)
    ax.set_ylabel("P(hypothesis) (%)")
    ax.grid(alpha=0.3)
    for i, c in enumerate(chain):
        ax.annotate(f"{c*100:.1f}%", (i, c*100),
                    textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    final = chain[-1]
    if final > 0.7:
        st.success(f"**Posterior: {final*100:.1f}%** — high confidence. Reasonable to act if expected value supports it.")
    elif final > 0.5:
        st.info(f"**Posterior: {final*100:.1f}%** — modest edge. Size accordingly (smaller than full Kelly).")
    elif final > 0.3:
        st.warning(f"**Posterior: {final*100:.1f}%** — low confidence. Position sizing should be very conservative or skip.")
    else:
        st.error(f"**Posterior: {final*100:.1f}%** — evidence does not support hypothesis. Don't bet.")


# ── Tab 3: Intuition ─────────────────────────────────────────

with tab_intuition:
    st.markdown("""
### Why Bayesian thinking matters for trading

Most traders update their beliefs **wrong**. They see a confirming piece of evidence and jump to "I'm definitely right." Or one disconfirming piece and abandon a thesis they had good reason to hold.

Bayesian updating is the **disciplined way to incorporate evidence**:
1. Start with a calibrated prior (what's the base rate?)
2. Each piece of evidence shifts your belief proportional to its likelihood ratio
3. Strong evidence (LR >> 1 or << 1) shifts a lot. Weak evidence shifts a little.
4. Updates **compound multiplicatively** — three weak supportive pieces of evidence do more than one strong one might suggest

### Likelihood ratios — how to estimate them

LR = P(evidence | hypothesis true) / P(evidence | hypothesis false).

**Examples:**

| Evidence | Approximate LR | Reasoning |
|---|---|---|
| Stock breaks 200-day MA | ~1.3 | Slightly more likely to keep rising in trends |
| Insider buying clusters | ~2.0 | Strong predictive of upside (60-70% hit rate) |
| Earnings whisper above consensus | ~1.5 | Some predictive, but priced in partially |
| Heavy unusual options activity | ~2-3 | Smart money signal, but noisy |
| Famous bear says "this is the top" | ~1.0 | No predictive value |
| 10% of float short + breakout | ~3-5 | Squeeze setup |

**Key insight:** LRs near 1.0 are useless. Only evidence with strong LR (≥ 2 or ≤ 0.5) meaningfully moves your belief. Most "news" is LR ≈ 1.0 — random noise dressed up as information.

### The "1% prior" problem

Many trades start with priors near 1% — e.g., "this stock will triple this year." Even with evidence at LR 5, your posterior is only ~5%. **You don't need to ignore tiny-prior bets** — but recognize that no amount of feel-good evidence makes them a good Kelly-sized bet.

### Where this connects to your dual-engine system

- **Earnings setup edge ratio** = a frequentist signal. Bayesian thinking layers in: how much of the historical pattern do I trust given my sample?
- **News alerts (score 7+/10)** = Claude's likelihood judgment. Treating these as Bayesian evidence with appropriate LR keeps you from overreacting.
- **Pattern analyzer feedback** = updating your prior on each strategy's edge. After 20 closed trades, your prior on "iron condors are profitable for me" should look very different than after 200.

### One-liner to remember

> **"Strong opinions, weakly held — and Bayesian updating tells you precisely how weakly."**
""")
