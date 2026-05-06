"""Trade Variance Simulator — internalize how wide outcome distributions are."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from prob_stats import (
    simulate_strategy, max_drawdown, longest_losing_streak,
    trades_for_significance,
)


st.set_page_config(page_title="Variance", page_icon="🎢", layout="wide")
st.title("🎢 Trade Variance Simulator")
st.caption("Even with positive edge, you'll have wild swings. See what 'variance' actually looks like.")

tab_run, tab_streak, tab_significance = st.tabs([
    "🎢 Run Simulation", "📉 Drawdowns & Streaks", "🔬 Statistical Significance"
])


# ── Tab 1: Equity curves + distribution ──────────────────────

with tab_run:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Strategy parameters")
        win_prob = st.slider("Win rate", 0.30, 0.90, 0.65, step=0.01)
        win_amount = st.number_input("Avg win ($ per trade)", min_value=0.1, value=1.0, step=0.1)
        loss_amount = st.number_input("Avg loss ($ per trade)", min_value=0.1, value=1.0, step=0.1)
        n_trades = st.slider("Number of trades", 20, 1000, 200)
        n_paths = st.slider("Number of paths to simulate", 50, 2000, 500)

        ev_per_trade = win_prob * win_amount - (1 - win_prob) * loss_amount
        st.divider()
        st.markdown(f"**Expected value per trade:** ${ev_per_trade:.3f}")
        st.markdown(f"**Expected value over {n_trades} trades:** ${ev_per_trade * n_trades:.2f}")
        if ev_per_trade <= 0:
            st.warning("Negative-EV strategy — paths will trend down on average.")

    with col2:
        seed = st.number_input("Random seed (change for different draws)", value=42, step=1)
        paths = simulate_strategy(win_prob, win_amount, loss_amount,
                                    n_trades=n_trades, n_paths=n_paths, seed=seed)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Equity curves: show 100 sample paths + median
        ax = axes[0]
        sample = paths[:min(100, n_paths)]
        for p in sample:
            ax.plot(p, color="#3b82f6", alpha=0.10, linewidth=0.5)
        ax.plot(np.median(paths, axis=0), color="#1e40af", linewidth=2.5, label="Median path")
        ax.plot(np.percentile(paths, 5, axis=0), color="#dc2626", linewidth=1.5, label="5th percentile (bad)")
        ax.plot(np.percentile(paths, 95, axis=0), color="#10b981", linewidth=1.5, label="95th percentile (good)")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative P&L ($)")
        ax.set_title(f"Equity curves — {n_paths} paths over {n_trades} trades")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.3)

        # Histogram of final P&L
        ax2 = axes[1]
        finals = paths[:, -1]
        ax2.hist(finals, bins=50, color="#3b82f6", alpha=0.7, edgecolor="white")
        ax2.axvline(0, color="gray", linewidth=0.5, linestyle=":")
        ax2.axvline(ev_per_trade * n_trades, color="green", linewidth=2,
                   label=f"Expected (${ev_per_trade * n_trades:.0f})")
        ax2.axvline(np.median(finals), color="orange", linewidth=2,
                   label=f"Median (${np.median(finals):.0f})")
        ax2.set_xlabel("Final P&L ($)")
        ax2.set_ylabel("# of paths")
        ax2.set_title("Distribution of final outcomes")
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Stats
        prob_loss = float((finals < 0).sum()) / n_paths * 100
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Mean final P&L", f"${finals.mean():.2f}")
        with col_b:
            st.metric("Median", f"${np.median(finals):.2f}")
        with col_c:
            st.metric("P(loss)", f"{prob_loss:.1f}%")
        with col_d:
            std = finals.std()
            st.metric("Std dev", f"${std:.2f}")


# ── Tab 2: Drawdowns and losing streaks ──────────────────────

with tab_streak:
    st.subheader("How bad can it get along the way?")
    st.caption("Even on profitable paths, you'll endure long losing streaks and deep drawdowns. Get familiar before they hit.")

    col1, col2 = st.columns([1, 2])
    with col1:
        win_prob_s = st.slider("Win rate", 0.30, 0.90, 0.65, step=0.01, key="ws")
        win_amt_s = st.number_input("Avg win", min_value=0.1, value=1.0, step=0.1, key="ws_w")
        loss_amt_s = st.number_input("Avg loss", min_value=0.1, value=1.0, step=0.1, key="ws_l")
        n_trades_s = st.slider("Trades", 50, 1000, 200, key="ws_t")
        n_paths_s = st.slider("Paths", 100, 2000, 500, key="ws_p")
        seed_s = st.number_input("Seed", value=42, step=1, key="ws_s")

    with col2:
        paths_s = simulate_strategy(win_prob_s, win_amt_s, loss_amt_s,
                                      n_trades=n_trades_s, n_paths=n_paths_s, seed=seed_s)

        # Compute max drawdown and longest losing streak per path
        drawdowns = np.array([max_drawdown(p) for p in paths_s])
        streaks = np.array([longest_losing_streak(p) for p in paths_s])

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].hist(drawdowns, bins=40, color="#dc2626", alpha=0.7, edgecolor="white")
        axes[0].axvline(np.median(drawdowns), color="black", linewidth=2,
                       label=f"Median ${np.median(drawdowns):.1f}")
        axes[0].axvline(np.percentile(drawdowns, 95), color="darkred", linewidth=2,
                       label=f"95th pct ${np.percentile(drawdowns, 95):.1f}")
        axes[0].set_xlabel("Max drawdown ($)")
        axes[0].set_ylabel("# of paths")
        axes[0].set_title("Distribution of max drawdowns")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].hist(streaks, bins=range(0, int(streaks.max()) + 2),
                    color="#f59e0b", alpha=0.7, edgecolor="white")
        axes[1].axvline(np.median(streaks), color="black", linewidth=2,
                       label=f"Median {np.median(streaks):.0f}")
        axes[1].axvline(np.percentile(streaks, 95), color="darkred", linewidth=2,
                       label=f"95th pct {np.percentile(streaks, 95):.0f}")
        axes[1].set_xlabel("Longest losing streak (# trades)")
        axes[1].set_ylabel("# of paths")
        axes[1].set_title("Distribution of longest losing streaks")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(f"""
### What this means

A **{win_prob_s*100:.0f}% win-rate strategy** with **{n_trades_s} trades** typically experiences:

- **Median max drawdown:** ${np.median(drawdowns):.2f}
- **Worst-case (95th percentile) max drawdown:** ${np.percentile(drawdowns, 95):.2f}
- **Median longest losing streak:** {np.median(streaks):.0f} trades in a row
- **Worst-case losing streak (95th pct):** {np.percentile(streaks, 95):.0f} trades in a row

Even on a winning strategy, expect drawdowns and losing streaks. **Mentally pre-commit to your strategy through these.** If you bail at the 5th consecutive loss when the median worst case is 8, you'll abandon real edges constantly.
""")


# ── Tab 3: Statistical significance ──────────────────────────

with tab_significance:
    st.subheader("How many trades before you can trust your edge?")
    st.caption("The dirty secret of backtesting: small samples mean even random noise looks like a real strategy.")

    col1, col2 = st.columns([1, 2])
    with col1:
        true_p = st.slider("True win rate", 0.40, 0.80, 0.55, step=0.01)
        baseline = st.slider("Baseline (no-edge)", 0.40, 0.55, 0.50, step=0.01)
        confidence = st.slider("Confidence level", 0.80, 0.99, 0.95, step=0.01)

    with col2:
        n_needed = trades_for_significance(true_p, baseline, confidence)

        if n_needed < 0:
            st.error(f"True rate {true_p*100:.1f}% ≤ baseline {baseline*100:.1f}% — no edge to confirm.")
        else:
            st.metric(
                f"Trades needed to demonstrate edge with {confidence*100:.0f}% confidence",
                f"{n_needed}"
            )

            st.markdown(f"""
**Reading this:** if your true win rate is **{true_p*100:.1f}%** and the no-edge baseline is **{baseline*100:.1f}%**,
you need approximately **{n_needed} trades** before you can statistically distinguish your edge from random noise
at {confidence*100:.0f}% confidence.

#### Why this matters

| Backtest size | Edge required to "look" significant |
|---|---|
| 20 trades | Edge needs to be huge (~15%+ above baseline) |
| 50 trades | Edge needs to be ~10%+ above baseline |
| 200 trades | ~5% edge becomes detectable |
| 1000+ trades | 2-3% edges become detectable |

**Most retail backtests have too few trades to trust.** A "60% win rate" strategy from 20 trades is essentially random — you can't tell if it's real edge or noise.
""")

        st.divider()
        st.markdown("""
### What to actually do

1. **Always check sample size.** A backtest with 30 trades is barely better than vibes.
2. **Out-of-sample validation.** Split your data: develop on 70%, validate on the last 30%. Edges that disappear out-of-sample were noise.
3. **Walk-forward testing.** Re-fit periodically as if you were trading live. Catches strategies that depend on lookahead.
4. **Compare to a benchmark, not just zero.** Beating zero is easy (any positive expected return). Beating a passive benchmark (SPY buy-and-hold) is the actual bar.
""")
