"""Kelly Calculator + Simulator — find the optimal bet size, then watch why."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from prob_stats import (
    kelly_fraction, expected_value_per_bet, simulate_kelly,
)


st.set_page_config(page_title="Kelly", page_icon="🎲", layout="wide")
st.title("🎲 Kelly Criterion")
st.caption("Find the bet size that maximizes long-run growth. Then see why over-betting destroys you.")

tab_calc, tab_sim, tab_intuition = st.tabs([
    "🧮 Calculator", "📈 Simulator", "💡 Why this works"
])


# ── Calculator tab ───────────────────────────────────────────

with tab_calc:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Inputs")
        win_prob = st.slider("Win probability", 0.0, 1.0, 0.55, step=0.01)
        win_amount = st.number_input("Win amount (per $1 bet)", min_value=0.01,
                                       value=1.0, step=0.1,
                                       help="If you bet $1 and win, you receive $X back as profit. 1.0 = +100%, 2.0 = +200%, etc.")
        loss_amount = st.number_input("Loss amount (per $1 bet)", min_value=0.01,
                                       value=1.0, step=0.1,
                                       help="If you bet $1 and lose, you lose $X. 1.0 = -100% (typical), 0.5 = stop-loss at 50%, etc.")

    with col2:
        kelly = kelly_fraction(win_prob, win_amount, loss_amount)
        ev = expected_value_per_bet(win_prob, win_amount, loss_amount)

        st.subheader("Output")

        if ev <= 0:
            st.error(f"❌ **Negative expected value** (${ev:.3f} per $1 bet). **Don't bet.** No Kelly fraction applies.")
        else:
            colA, colB, colC = st.columns(3)
            with colA:
                st.metric("Full Kelly", f"{kelly*100:.1f}%",
                         help="Theoretically optimal — maximizes long-run growth rate")
            with colB:
                st.metric("Half Kelly (recommended)", f"{kelly*50:.1f}%",
                         help="Same expected return as Full Kelly with ~½ the volatility — the practical choice")
            with colC:
                st.metric("Expected value/bet", f"+${ev:.3f}",
                         help="Expected profit per $1 wagered")

            st.divider()
            st.markdown("### How to use this")
            st.markdown(f"""
You believe you have **{win_prob*100:.0f}%** chance of winning. Wins pay **{win_amount:.2f}x** your stake; losses cost **{loss_amount:.2f}x**.

- **Optimal bankroll fraction:** `{kelly*100:.1f}%`
- **Recommended (Half Kelly):** `{kelly*50:.1f}%` — same growth rate, less drawdown
- **At 2× Kelly:** growth rate falls to zero — you have a positive-EV bet but the volatility drag eats it
- **Beyond 2× Kelly:** negative growth even though each bet is +EV. **Bankruptcy in the long run.**
""")

            if win_prob > 0 and loss_amount > 0:
                edge = win_prob * win_amount - (1 - win_prob) * loss_amount
                st.caption(f"Per-bet edge: ${edge:.3f}. That's the **average** — variance is much wider.")


# ── Simulator tab ────────────────────────────────────────────

with tab_sim:
    st.subheader("Run thousands of simulated trade sequences")
    st.caption("Same edge, different bet sizes. Watch what happens to the median path.")

    col1, col2 = st.columns([1, 2])
    with col1:
        win_prob_s = st.slider("Win probability", 0.0, 1.0, 0.60, step=0.01, key="sp")
        win_amt_s = st.number_input("Win amount", min_value=0.01, value=1.0, step=0.1, key="sw")
        loss_amt_s = st.number_input("Loss amount", min_value=0.01, value=1.0, step=0.1, key="sl")
        n_trades = st.slider("Trades per path", 10, 500, 100, key="snt")
        n_paths = st.slider("# of simulated paths", 50, 2000, 500, key="snp")
        st.caption(f"Computed Kelly: **{kelly_fraction(win_prob_s, win_amt_s, loss_amt_s)*100:.1f}%**")

    with col2:
        kelly_s = kelly_fraction(win_prob_s, win_amt_s, loss_amt_s)
        if kelly_s <= 0:
            st.error("Negative EV — nothing to simulate. Adjust inputs above.")
            st.stop()

        # Simulate at multiple bet fractions: 0.5x, 1x, 1.5x, 2x Kelly
        fractions = [0.5, 1.0, 1.5, 2.0]
        labels = ["Half Kelly (0.5×)", "Full Kelly (1×)", "Aggressive (1.5×)", "Reckless (2×)"]
        colors = ["#10b981", "#2563eb", "#f59e0b", "#dc2626"]

        # Same RNG seed across all so they're directly comparable
        seed = 42
        results = []
        for f in fractions:
            paths = simulate_kelly(win_prob_s, win_amt_s, loss_amt_s,
                                    bet_fraction=f * kelly_s,
                                    n_trades=n_trades, n_paths=n_paths,
                                    seed=seed)
            results.append(paths)

        # Plot equity curves (subset)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        ax = axes[0]
        sample_paths = 30
        for paths, label, color in zip(results, labels, colors):
            sub = paths[:sample_paths]
            for p in sub:
                ax.plot(p, color=color, alpha=0.15, linewidth=0.7)
            # Median
            ax.plot(np.median(paths, axis=0), color=color, linewidth=2.5, label=label)
        ax.axhline(1, color="gray", linewidth=0.5, linestyle=":")
        ax.set_yscale("log")
        ax.set_xlabel(f"Trade #")
        ax.set_ylabel("Bankroll (log scale, starts at $1)")
        ax.set_title(f"Median bankroll across {n_paths} paths — heavy lines are medians")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.3)

        # Histogram of final bankrolls
        ax2 = axes[1]
        for paths, label, color in zip(results, labels, colors):
            final = paths[:, -1]
            log_final = np.log10(np.maximum(final, 1e-3))  # cap to avoid log(0)
            ax2.hist(log_final, bins=40, alpha=0.4, label=label, color=color)
        ax2.axvline(0, color="gray", linewidth=0.5, linestyle=":")
        ax2.set_xlabel("log10(final bankroll)")
        ax2.set_ylabel("# of paths")
        ax2.set_title("Distribution of final bankrolls")
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Summary stats
        st.divider()
        st.markdown("### Summary stats")
        rows = []
        for paths, label in zip(results, labels):
            final = paths[:, -1]
            rows.append({
                "Strategy": label,
                "Mean final $": f"${final.mean():.2f}",
                "Median final $": f"${np.median(final):.2f}",
                "Max final $": f"${final.max():.2f}",
                "% Busted (≤ $0.10)": f"{int((final < 0.10).sum())/n_paths*100:.1f}%",
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

        st.info("👉 **Notice the gap between mean and median** as bet size grows. Bigger bets have higher *mean* but the *median* (the typical trader) does worse — that's volatility drag eating the edge.")


# ── Intuition tab ────────────────────────────────────────────

with tab_intuition:
    st.markdown("""
### Why Kelly works

Kelly maximizes the **geometric** (compound) growth rate of your bankroll, not the **arithmetic** (average) profit. These two are different:

- **Arithmetic mean** is what's pretty on a brochure: "average return is +20% per year"
- **Geometric mean** is what your account actually does: compounding wins and losses
- A sequence of +50% / −50% has arithmetic mean 0% but geometric mean −13.4%

Volatility eats compound returns. Kelly is the fraction that maximizes compound growth given your edge.

### The Kelly formula, decoded

For a simple bet (win $b on a $1 bet, lose $1 on a loss), with win probability $p$:

$$f^* = \\frac{p \\cdot b - (1-p)}{b}$$

Equivalently: `(your edge) / (your odds)`.

- **More edge → bigger fraction**
- **Bigger payoff → smaller fraction needed** (counter-intuitive but true)
- **Negative edge → negative fraction → don't bet**

### Why the simulator results matter

If you experiment with the simulator, you'll see:

1. **Half Kelly has the best risk-adjusted return.** Same growth, less variance. This is what experienced traders actually use.
2. **2× Kelly is a coin flip.** Same expected growth as 0× Kelly (i.e., zero) — even though every individual bet is +EV.
3. **3× Kelly is bankruptcy.** Negative growth despite positive-EV bets. Variance drag dominates.

### Edward Thorp's lesson

Thorp brought Kelly from blackjack to Wall Street. His rule was always to size below full Kelly because:

- Real-world edges aren't precisely known (Kelly assumes you do)
- Drawdowns at full Kelly are emotionally untradeable (50%+ drawdowns are typical)
- The cost of half-Kelly is ~half the growth rate; the benefit is ~quarter the variance

For your dual-engine trading:
- Estimate your edge conservatively
- Size at half-Kelly or even quarter-Kelly
- This trades a smaller fraction of theoretical profit for a much higher chance of staying in the game

### One-liner to remember

> **"Survive long enough for the edge to compound."**

Going broke ends the game even if your edge was real. Kelly is the math of how to never go broke.
""")
