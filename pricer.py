"""Black-Scholes option pricing + Greeks + implied volatility solver.

Pure Python (no external dependencies beyond numpy + scipy.stats.norm).
Used for educational understanding and as a fallback when yfinance IV
data is stale (e.g., when markets are closed).

Conventions:
  S = spot price
  K = strike price
  T = time to expiration in YEARS (e.g. 30 days = 30/365)
  r = annualized risk-free rate as decimal (e.g. 0.045 for 4.5%)
  sigma = annualized implied volatility as decimal (e.g. 0.30 for 30%)
  q = annualized dividend yield as decimal (default 0)
  option_type = "call" or "put"

All Greeks returned in standard human units:
  delta: per $1 stock move (range −1 to +1)
  gamma: per $1 stock move
  theta: per CALENDAR day (i.e. annual / 365)
  vega: per 1 percentage point of IV change (i.e. annual / 100)
  rho: per 1 percentage point of rate change (annual / 100)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

# ── Risk-free rate default ───────────────────────────────────
# Approximate current US 1-year Treasury yield. Tune as needed.
DEFAULT_RATE = 0.045


def _d1_d2(S, K, T, r, sigma, q=0.0):
    """Standard d1, d2 from Black-Scholes."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return None, None
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


def black_scholes(S, K, T, r, sigma, option_type="call", q=0.0) -> float:
    """Black-Scholes-Merton price for a European option.

    Approximation for American equity options that don't pay imminent dividends.
    """
    if T <= 0:
        # At expiration, value = intrinsic
        if option_type == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if d1 is None:
        return 0.0

    if option_type == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


# ── Greeks ───────────────────────────────────────────────────

def delta(S, K, T, r, sigma, option_type="call", q=0.0) -> float:
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    if d1 is None:
        return 0.0
    if option_type == "call":
        return math.exp(-q * T) * norm.cdf(d1)
    return -math.exp(-q * T) * norm.cdf(-d1)


def gamma(S, K, T, r, sigma, q=0.0) -> float:
    """Same for calls and puts."""
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    if d1 is None:
        return 0.0
    return (math.exp(-q * T) * norm.pdf(d1)) / (S * sigma * math.sqrt(T))


def vega(S, K, T, r, sigma, q=0.0) -> float:
    """Vega per 1% (1 percentage point) change in IV."""
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    if d1 is None:
        return 0.0
    # Annual vega is S * exp(-qT) * pdf(d1) * sqrt(T)
    # Divide by 100 to express per 1 percentage point of IV
    return S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T) / 100


def theta(S, K, T, r, sigma, option_type="call", q=0.0) -> float:
    """Theta per CALENDAR day (annual theta / 365)."""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if d1 is None:
        return 0.0

    first_term = -(S * math.exp(-q * T) * norm.pdf(d1) * sigma) / (2 * math.sqrt(T))
    if option_type == "call":
        annual = (first_term
                  - r * K * math.exp(-r * T) * norm.cdf(d2)
                  + q * S * math.exp(-q * T) * norm.cdf(d1))
    else:
        annual = (first_term
                  + r * K * math.exp(-r * T) * norm.cdf(-d2)
                  - q * S * math.exp(-q * T) * norm.cdf(-d1))
    return annual / 365.0


def rho(S, K, T, r, sigma, option_type="call", q=0.0) -> float:
    """Rho per 1% (1 percentage point) change in rates."""
    _, d2 = _d1_d2(S, K, T, r, sigma, q)
    if d2 is None:
        return 0.0
    if option_type == "call":
        annual = K * T * math.exp(-r * T) * norm.cdf(d2)
    else:
        annual = -K * T * math.exp(-r * T) * norm.cdf(-d2)
    return annual / 100


# ── Implied vol solver ───────────────────────────────────────

def implied_volatility(market_price, S, K, T, r, option_type="call", q=0.0,
                        tol=1e-5, max_iter=100) -> float | None:
    """Solve for IV given a market price using Newton-Raphson, fallback to bisection.

    Returns None if no solution found (e.g. price below intrinsic).
    """
    if T <= 0 or market_price <= 0:
        return None

    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if market_price < intrinsic - 0.01:
        return None  # Arbitrage — option below intrinsic

    # Newton-Raphson with sigma=0.3 starting guess
    sigma = 0.3
    for _ in range(max_iter):
        price = black_scholes(S, K, T, r, sigma, option_type, q)
        v = vega(S, K, T, r, sigma, q) * 100  # back to "per 1.0 IV" for derivative
        if abs(v) < 1e-10:
            break
        diff = market_price - price
        if abs(diff) < tol:
            return sigma
        sigma = sigma + diff / v
        if sigma <= 0 or sigma > 5:
            break  # diverging — fall through to bisection

    # Bisection fallback (always converges, just slower)
    lo, hi = 1e-4, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        price = black_scholes(S, K, T, r, mid, option_type, q)
        if abs(price - market_price) < tol:
            return mid
        if price < market_price:
            lo = mid
        else:
            hi = mid
    return None


# ── Convenience wrapper ──────────────────────────────────────

@dataclass
class OptionPricing:
    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    intrinsic: float
    extrinsic: float

    def summary(self) -> str:
        return (f"Price: ${self.price:.3f}  "
                f"(intrinsic ${self.intrinsic:.2f}, extrinsic ${self.extrinsic:.2f})\n"
                f"Δ {self.delta:+.4f}  Γ {self.gamma:+.4f}  "
                f"Θ ${self.theta:+.4f}/day  V ${self.vega:+.4f}/IV%  "
                f"ρ ${self.rho:+.4f}/rate%")


def price_with_greeks(S, K, T, r, sigma, option_type="call", q=0.0) -> OptionPricing:
    """One-call pricing + all Greeks."""
    price = black_scholes(S, K, T, r, sigma, option_type, q)
    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    return OptionPricing(
        price=price,
        delta=delta(S, K, T, r, sigma, option_type, q),
        gamma=gamma(S, K, T, r, sigma, q),
        theta=theta(S, K, T, r, sigma, option_type, q),
        vega=vega(S, K, T, r, sigma, q),
        rho=rho(S, K, T, r, sigma, option_type, q),
        intrinsic=intrinsic,
        extrinsic=max(price - intrinsic, 0),
    )


# ── Vectorized variants for plotting ─────────────────────────

def price_curve(S_array, K, T, r, sigma, option_type="call", q=0.0):
    """Price across an array of spots (for P&L diagrams)."""
    return np.array([
        black_scholes(s, K, T, r, sigma, option_type, q) for s in S_array
    ])


def delta_curve(S_array, K, T, r, sigma, option_type="call", q=0.0):
    return np.array([
        delta(s, K, T, r, sigma, option_type, q) for s in S_array
    ])


def gamma_curve(S_array, K, T, r, sigma, q=0.0):
    return np.array([gamma(s, K, T, r, sigma, q) for s in S_array])


def theta_curve(S_array, K, T, r, sigma, option_type="call", q=0.0):
    return np.array([
        theta(s, K, T, r, sigma, option_type, q) for s in S_array
    ])


def vega_curve(S_array, K, T, r, sigma, q=0.0):
    return np.array([vega(s, K, T, r, sigma, q) for s in S_array])


if __name__ == "__main__":
    # NVDA call example: spot 200, strike 200, 30 days, IV 35%, rate 4.5%
    print("\nNVDA $200 call, 30d, 35% IV, 4.5% rate")
    print("=" * 60)
    p = price_with_greeks(S=200, K=200, T=30/365, r=0.045, sigma=0.35, option_type="call")
    print(p.summary())

    print("\nNVDA $200 put, same params")
    print("=" * 60)
    p = price_with_greeks(S=200, K=200, T=30/365, r=0.045, sigma=0.35, option_type="put")
    print(p.summary())

    # IV solver test: given market price, recover IV
    market_price = 7.50
    iv = implied_volatility(market_price, S=200, K=200, T=30/365, r=0.045)
    print(f"\nIV solver: ${market_price} ATM call → IV = {iv*100:.1f}%")
