"""Trade Sizer — Kelly applied as a position-sizing tool, with safety adjustments."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from prob_stats import kelly_fraction, expected_value_per_bet


st.set_page_config(page_title="Sizer", page_icon="📏", layout="wide")
st.title("📏 Trade Sizer")
st.caption("Translate Kelly into concrete dollar risk and contract counts. Adjust for the real-world frictions Kelly pretends don't exist.")


# ── Inputs ───────────────────────────────────────────────────

col_in, col_out = st.columns([1, 2])

with col_in:
    st.subheader("Inputs")

    bankroll = st.number_input(
        "Bankroll ($)", min_value=100.0, value=10000.0, step=500.0,
        help="Total trading capital you'd consider deploying.",
    )

    st.markdown("**Edge estimate**")
    win_prob = st.slider("Win probability", 0.30, 0.95, 0.70, step=0.01,
                          help="Your honest estimate of P(win). Be conservative — over-estimating leads to over-betting.")

    win_amount = st.number_input("Average win ($/contract)",
                                   min_value=1.0, value=150.0, step=10.0,
                                   help="Net profit per contract on a winning trade. For a credit spread, this is the credit collected (× 100).")
    loss_amount = st.number_input("Average loss ($/contract)",
                                    min_value=1.0, value=350.0, step=10.0,
                                    help="Max loss per contract. For a defined-risk spread, this is (width − credit) × 100.")

    st.divider()
    st.markdown("**Real-world adjustments**")

    correlated_positions = st.slider(
        "Number of correlated positions you'd open simultaneously", 1, 10, 1,
        help="If you'd take 4 semi-conductor names at once, set this to 4. Effective Kelly divides by this number.",
    )

    edge_confidence = st.slider(
        "Confidence in your edge estimate", 0.20, 1.0, 0.50, step=0.05,
        help="1.0 = certain (only true for blackjack). 0.5 = decent. 0.3 = weak prior. Multiplies Kelly by this factor.",
    )


# ── Math ─────────────────────────────────────────────────────

ev_per_bet = expected_value_per_bet(win_prob, win_amount, loss_amount)
edge_per_dollar = ev_per_bet / loss_amount  # per $1 of risk

full_kelly = kelly_fraction(win_prob, win_amount, loss_amount)
half_kelly = full_kelly * 0.5
quarter_kelly = full_kelly * 0.25
adjusted_kelly = full_kelly * edge_confidence / correlated_positions

# Dollar risk and contracts at each level
def at_fraction(f):
    risk = bankroll * f
    contracts = max(int(risk / loss_amount), 0) if loss_amount > 0 else 0
    actual_risk = contracts * loss_amount
    return {
        "fraction": f,
        "risk": risk,
        "contracts": contracts,
        "actual_risk": actual_risk,
    }

approaches = [
    ("Full Kelly", full_kelly, "Theoretically optimal for known edge", "#dc2626"),
    ("Half Kelly", half_kelly, "Same growth rate, ~half the volatility — practical baseline", "#f59e0b"),
    ("Quarter Kelly", quarter_kelly, "Conservative — survives bad edge-estimates", "#10b981"),
    ("Edge-adjusted", adjusted_kelly,
     f"Half-Kelly × your confidence ({edge_confidence:.0%}) ÷ correlated positions ({correlated_positions})",
     "#2563eb"),
]


# ── Output ───────────────────────────────────────────────────

with col_out:
    if ev_per_bet <= 0:
        st.error(f"❌ **Negative expected value** (${ev_per_bet:.2f} per contract). Not a Kelly-sized bet — don't take this trade at all.")
        st.stop()

    st.subheader("Recommended sizing")

    rows = []
    for name, frac, note, _ in approaches:
        a = at_fraction(max(frac, 0))
        rows.append({
            "Approach": name,
            "Kelly fraction": f"{frac*100:.1f}%",
            "$ at risk": f"${a['risk']:,.0f}",
            "# contracts": a["contracts"],
            "Actual $ risk": f"${a['actual_risk']:,.0f}",
            "Note": note,
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Bar chart visualization
    fig, ax = plt.subplots(figsize=(10, 4))
    names = [a[0] for a in approaches]
    risks = [bankroll * max(a[1], 0) for a in approaches]
    colors = [a[3] for a in approaches]
    bars = ax.barh(names, risks, color=colors, alpha=0.8, edgecolor="white")
    for bar, r in zip(bars, risks):
        ax.annotate(f"${r:,.0f}", (r, bar.get_y() + bar.get_height()/2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
    ax.axvline(bankroll * 0.05, color="gray", linestyle=":", linewidth=1,
               label="Common discipline cap (5% / trade)")
    ax.set_xlabel(f"Dollar risk on $-bankroll {bankroll:,.0f}")
    ax.set_title("Sizing approaches compared")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ── Recommendation banner ────────────────────────────────────

st.divider()

rec = at_fraction(max(adjusted_kelly, 0))

if rec["contracts"] == 0:
    st.warning(
        f"### ⏸ Sit out\n"
        f"After confidence + correlation adjustments, recommended risk is ${rec['risk']:,.0f}, "
        f"but your max loss per contract (${loss_amount:,.0f}) exceeds that. "
        f"Either take fewer contracts than 1 isn't possible, or skip this trade."
    )
elif rec["actual_risk"] / bankroll > 0.10:
    st.info(
        f"### 🎯 Recommended: **{rec['contracts']} contract(s)** (${rec['actual_risk']:,.0f} risk)\n"
        f"This is {rec['actual_risk']/bankroll*100:.1f}% of your bankroll. "
        f"Healthy size for a high-conviction setup but watch correlation if you have other positions."
    )
else:
    st.success(
        f"### 🎯 Recommended: **{rec['contracts']} contract(s)** (${rec['actual_risk']:,.0f} risk)\n"
        f"This is {rec['actual_risk']/bankroll*100:.1f}% of your bankroll — well within typical discipline."
    )

# Edge math summary
st.markdown("### Edge math walkthrough")
b = win_amount / loss_amount
edge_dollars = win_prob * win_amount - (1 - win_prob) * loss_amount
st.markdown(f"""
- Win probability: **{win_prob*100:.0f}%**  |  Loss probability: **{(1-win_prob)*100:.0f}%**
- Payoff ratio: **{b:.2f}** (win ${win_amount:.0f} : risk ${loss_amount:.0f})
- Expected value per contract: **${edge_dollars:.2f}**
- Full Kelly = (p × b − q) / b = ({win_prob:.2f} × {b:.2f} − {1-win_prob:.2f}) / {b:.2f} = **{full_kelly*100:.1f}%**
- After edge-confidence ({edge_confidence:.0%}) and correlation (÷{correlated_positions}): **{adjusted_kelly*100:.1f}%**
""")


# ── Educational footer ───────────────────────────────────────

with st.expander("💡 The discipline most traders eventually adopt"):
    st.markdown("""
After running this calculator across realistic scenarios, most disciplined traders settle on rules like:

| Rule | Rationale |
|---|---|
| **Max 5% risk per single trade** | Caps damage from any single edge-estimate being wrong |
| **Max 15% risk across correlated positions** | Limits sector / regime concentration |
| **Max 30% total open risk** | Leaves room to add when great setups appear |
| **Half-Kelly default sizing** | ~Same growth rate, ~half the volatility |
| **Quarter-Kelly when edge estimate is uncertain** | When you've never traded this setup before |
| **Full Kelly: only with proven edge** | After 50+ closed trades confirm the edge |

The math says one thing. Reality has frictions — slippage, IV crush, correlated drawdowns. Be more conservative than Kelly suggests, especially while learning.
""")
