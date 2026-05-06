"""Black-Scholes Playground — interactive pricer + Greeks visualization."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from pricer import (
    black_scholes, price_with_greeks, implied_volatility,
    price_curve, delta_curve, gamma_curve, theta_curve, vega_curve,
    DEFAULT_RATE,
)

st.set_page_config(page_title="BS Pricer", page_icon="🧪", layout="wide")
st.title("Black-Scholes Playground")
st.caption("Build intuition for option pricing and Greeks by adjusting inputs and watching everything respond.")

tab_calc, tab_greeks, tab_iv, tab_compare = st.tabs([
    "🧮 Pricer", "📈 Greeks vs Strike", "🔍 IV Solver", "↔️ Two-leg Compare"
])

# ── Tab 1: Single-option pricer ──────────────────────────────

with tab_calc:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Inputs")
        S = st.number_input("Spot price S", min_value=1.0, value=200.0, step=1.0)
        K = st.number_input("Strike price K", min_value=1.0, value=200.0, step=1.0)
        days = st.slider("Days to expiration", 1, 365, 30)
        T = days / 365.0
        sigma_pct = st.slider("Implied volatility σ (%)", 5.0, 200.0, 35.0, step=1.0)
        sigma = sigma_pct / 100
        rate_pct = st.slider("Risk-free rate (%)", 0.0, 10.0, DEFAULT_RATE * 100, step=0.25)
        r = rate_pct / 100
        opt_type = st.radio("Type", ["call", "put"], horizontal=True)

    with col2:
        st.subheader("Output")
        result = price_with_greeks(S, K, T, r, sigma, opt_type)

        # Big price display
        st.metric(f"{opt_type.upper()} price", f"${result.price:.3f}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Intrinsic", f"${result.intrinsic:.2f}")
            st.metric("Extrinsic (time value)", f"${result.extrinsic:.3f}")
        with col_b:
            moneyness = (S - K) / K * 100 if opt_type == "call" else (K - S) / K * 100
            state = "ITM" if moneyness > 0 else "ATM" if abs(moneyness) < 0.5 else "OTM"
            st.metric("Moneyness", f"{state} ({moneyness:+.1f}%)")
            st.metric("Days to expiration", days)

        st.divider()
        st.subheader("Greeks")
        col_d, col_g, col_t, col_v, col_r = st.columns(5)
        with col_d:
            st.metric("Δ Delta", f"{result.delta:+.4f}",
                     help="P&L per $1 stock move")
        with col_g:
            st.metric("Γ Gamma", f"{result.gamma:+.4f}",
                     help="Δ change per $1 stock move")
        with col_t:
            st.metric("Θ Theta", f"${result.theta:+.4f}",
                     help="P&L per calendar day (decay)")
        with col_v:
            st.metric("V Vega", f"${result.vega:+.4f}",
                     help="P&L per 1pp IV change")
        with col_r:
            st.metric("ρ Rho", f"${result.rho:+.4f}",
                     help="P&L per 1pp rate change")

    # P&L curves
    st.divider()
    st.subheader("Payoff diagrams")

    s_range = np.linspace(S * 0.7, S * 1.3, 200)
    price_now = price_curve(s_range, K, T, r, sigma, opt_type)
    price_at_exp = price_curve(s_range, K, 1e-6, r, sigma, opt_type)
    pnl_now = price_now - result.price
    pnl_at_exp = price_at_exp - result.price

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(s_range, pnl_now, linewidth=2, label=f"Now ({days} DTE)", color="#2563eb")
    ax.plot(s_range, pnl_at_exp, linewidth=2, label="At expiration", color="#dc2626", linestyle="--")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(S, color="gray", linewidth=0.5, linestyle=":")
    ax.fill_between(s_range, 0, pnl_at_exp, where=(pnl_at_exp > 0), alpha=0.15, color="green")
    ax.fill_between(s_range, 0, pnl_at_exp, where=(pnl_at_exp < 0), alpha=0.15, color="red")
    ax.set_xlabel(f"Stock price (current ${S})")
    ax.set_ylabel(f"P&L per share for long {opt_type}")
    ax.set_title(f"Long {opt_type.upper()} — strike ${K}, {days}d, IV {sigma_pct}%")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.caption("**The gap between the curves is theta** — the value time contributes that decays as expiration approaches.")


# ── Tab 2: Greeks vs Strike ──────────────────────────────────

with tab_greeks:
    st.subheader("Greeks across strikes")
    st.caption("How each Greek changes as you move the strike. Pick the same scenario and see the curves.")

    col1, col2 = st.columns([1, 3])
    with col1:
        S2 = st.number_input("Spot S", min_value=1.0, value=200.0, step=1.0, key="s2")
        days2 = st.slider("Days to expiration", 1, 365, 30, key="d2")
        T2 = days2 / 365.0
        sigma2 = st.slider("IV σ (%)", 5.0, 200.0, 35.0, step=1.0, key="sig2") / 100
        opt_type2 = st.radio("Type", ["call", "put"], horizontal=True, key="ot2")

    with col2:
        K_range = np.linspace(S2 * 0.7, S2 * 1.3, 100)
        prices = price_curve(K_range, K_range[0], T2, DEFAULT_RATE, sigma2, opt_type2)
        # Compute Greeks across strikes for fixed spot
        deltas = np.array([
            delta_curve([S2], K, T2, DEFAULT_RATE, sigma2, opt_type2)[0]
            for K in K_range
        ])
        gammas = np.array([
            gamma_curve([S2], K, T2, DEFAULT_RATE, sigma2)[0]
            for K in K_range
        ])
        thetas = np.array([
            theta_curve([S2], K, T2, DEFAULT_RATE, sigma2, opt_type2)[0]
            for K in K_range
        ])
        vegas = np.array([
            vega_curve([S2], K, T2, DEFAULT_RATE, sigma2)[0]
            for K in K_range
        ])

        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, vals, title, color in [
            (axes[0, 0], deltas, "Δ Delta", "#2563eb"),
            (axes[0, 1], gammas, "Γ Gamma", "#7c3aed"),
            (axes[1, 0], thetas, "Θ Theta ($/day)", "#dc2626"),
            (axes[1, 1], vegas, "V Vega ($/1pp IV)", "#059669"),
        ]:
            ax.plot(K_range, vals, linewidth=2, color=color)
            ax.axvline(S2, color="gray", linewidth=0.5, linestyle=":")
            ax.axhline(0, color="gray", linewidth=0.3)
            ax.set_xlabel("Strike")
            ax.set_title(title)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(f"Vertical dotted line = current spot ${S2}. Notice gamma and vega peak ATM; theta is most negative ATM (most extrinsic to bleed).")


# ── Tab 3: IV Solver ─────────────────────────────────────────

with tab_iv:
    st.subheader("Implied Volatility Solver")
    st.caption("Given a market option price, recover the implied vol that produced it.")

    col1, col2 = st.columns(2)
    with col1:
        S3 = st.number_input("Spot", min_value=1.0, value=200.0, key="s3")
        K3 = st.number_input("Strike", min_value=1.0, value=200.0, key="k3")
        days3 = st.slider("Days to exp", 1, 365, 30, key="d3")
        rate3 = st.slider("Rate (%)", 0.0, 10.0, DEFAULT_RATE * 100, key="r3") / 100
        opt3 = st.radio("Type", ["call", "put"], horizontal=True, key="ot3")
    with col2:
        market_price = st.number_input("Market price of option", min_value=0.0,
                                        value=7.50, step=0.05, key="mp")

        if st.button("Solve for IV", type="primary"):
            iv = implied_volatility(market_price, S3, K3, days3 / 365, rate3, opt3)
            if iv is None:
                st.error("No solution — price may be below intrinsic value.")
            else:
                st.success(f"### Implied Volatility: **{iv*100:.2f}%**")

                # Show the resulting Greeks at this IV
                result3 = price_with_greeks(S3, K3, days3 / 365, rate3, iv, opt3)
                st.markdown(f"**Greeks at IV {iv*100:.2f}%:**")
                cols = st.columns(5)
                cols[0].metric("Δ", f"{result3.delta:+.3f}")
                cols[1].metric("Γ", f"{result3.gamma:+.4f}")
                cols[2].metric("Θ", f"${result3.theta:+.3f}")
                cols[3].metric("V", f"${result3.vega:+.3f}")
                cols[4].metric("ρ", f"${result3.rho:+.3f}")


# ── Tab 4: Compare two legs (debit/credit spread quick math) ─

with tab_compare:
    st.subheader("Two-leg comparison")
    st.caption("Compare two options side-by-side — useful for spread building.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Shared inputs**")
        S4 = st.number_input("Spot", min_value=1.0, value=200.0, key="s4")
        days4 = st.slider("Days to exp", 1, 365, 30, key="d4")
        sigma4 = st.slider("IV (%)", 5.0, 200.0, 35.0, key="sig4") / 100
        rate4 = st.slider("Rate (%)", 0.0, 10.0, DEFAULT_RATE * 100, key="r4") / 100
        T4 = days4 / 365.0

    with col2:
        st.markdown("**Leg A**")
        K_a = st.number_input("Strike A", min_value=1.0, value=195.0, key="ka")
        type_a = st.selectbox("Type A", ["call", "put"], key="ta")
        side_a = st.selectbox("Side A", ["long", "short"], key="sa")
        a = price_with_greeks(S4, K_a, T4, rate4, sigma4, type_a)
        sign_a = 1 if side_a == "long" else -1
        st.metric("Price", f"${a.price * sign_a:+.3f}")
        st.caption(f"Δ {a.delta * sign_a:+.3f}  Γ {a.gamma * sign_a:+.4f}")
        st.caption(f"Θ ${a.theta * sign_a:+.3f}  V ${a.vega * sign_a:+.3f}")

    with col3:
        st.markdown("**Leg B**")
        K_b = st.number_input("Strike B", min_value=1.0, value=205.0, key="kb")
        type_b = st.selectbox("Type B", ["call", "put"], key="tb")
        side_b = st.selectbox("Side B", ["long", "short"], key="sb", index=1)
        b = price_with_greeks(S4, K_b, T4, rate4, sigma4, type_b)
        sign_b = 1 if side_b == "long" else -1
        st.metric("Price", f"${b.price * sign_b:+.3f}")
        st.caption(f"Δ {b.delta * sign_b:+.3f}  Γ {b.gamma * sign_b:+.4f}")
        st.caption(f"Θ ${b.theta * sign_b:+.3f}  V ${b.vega * sign_b:+.3f}")

    st.divider()
    net_price = a.price * sign_a + b.price * sign_b
    net_delta = a.delta * sign_a + b.delta * sign_b
    net_gamma = a.gamma * sign_a + b.gamma * sign_b
    net_theta = a.theta * sign_a + b.theta * sign_b
    net_vega = a.vega * sign_a + b.vega * sign_b

    st.markdown(f"### Net position")
    if net_price > 0:
        st.markdown(f"**Net DEBIT: ${net_price:.3f}**  (you pay)")
    else:
        st.markdown(f"**Net CREDIT: ${-net_price:.3f}**  (you receive)")

    cols = st.columns(4)
    cols[0].metric("Net Δ", f"{net_delta:+.3f}")
    cols[1].metric("Net Γ", f"{net_gamma:+.4f}")
    cols[2].metric("Net Θ", f"${net_theta:+.3f}")
    cols[3].metric("Net V", f"${net_vega:+.3f}")

    # P&L diagram of the combined position
    s_range = np.linspace(S4 * 0.7, S4 * 1.3, 200)
    pnl_at_exp_a = sign_a * (price_curve(s_range, K_a, 1e-6, rate4, sigma4, type_a) - a.price)
    pnl_at_exp_b = sign_b * (price_curve(s_range, K_b, 1e-6, rate4, sigma4, type_b) - b.price)
    pnl_total = pnl_at_exp_a + pnl_at_exp_b

    pnl_now_a = sign_a * (price_curve(s_range, K_a, T4, rate4, sigma4, type_a) - a.price)
    pnl_now_b = sign_b * (price_curve(s_range, K_b, T4, rate4, sigma4, type_b) - b.price)
    pnl_now_total = pnl_now_a + pnl_now_b

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(s_range, pnl_now_total, linewidth=2, label="Now", color="#2563eb")
    ax.plot(s_range, pnl_total, linewidth=2, linestyle="--", label="At expiration", color="#dc2626")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(S4, color="gray", linewidth=0.5, linestyle=":")
    ax.fill_between(s_range, 0, pnl_total, where=(pnl_total > 0), alpha=0.15, color="green")
    ax.fill_between(s_range, 0, pnl_total, where=(pnl_total < 0), alpha=0.15, color="red")
    ax.set_xlabel("Stock price")
    ax.set_ylabel("P&L per share")
    ax.set_title(f"{side_a.title()} {type_a} ${K_a} + {side_b.title()} {type_b} ${K_b}")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
