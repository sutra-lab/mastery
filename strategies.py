"""Options strategy definitions — used by the Options Drill page.

Each strategy has:
  - When to use (the trigger)
  - IV bias, direction bias
  - Greeks signs (delta/theta/vega)
  - Payoff function at expiry — for P&L diagrams
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Strategy:
    name: str
    short_desc: str
    when_to_use: str            # the trigger sentence
    iv_bias: str                # "cheap" | "expensive" | "neutral"
    direction: str              # "bullish" | "bearish" | "neutral" | "directional"
    delta: str                  # "long" | "short" | "neutral"
    theta: str                  # "positive" (you collect) | "negative" (you pay) | "small"
    vega: str                   # "long" (helps if IV up) | "short" | "small"
    max_profit: str
    max_loss: str
    payoff: Callable            # (spot_array, params) → P&L array

    def greeks_summary(self) -> str:
        return f"Δ {self.delta}  |  Θ {self.theta}  |  V {self.vega}"


# ── Payoff functions (per share, before debit/credit) ────────

def _long_call(s, k, premium):       return np.maximum(s - k, 0) - premium
def _long_put(s, k, premium):        return np.maximum(k - s, 0) - premium
def _short_call(s, k, premium):      return premium - np.maximum(s - k, 0)
def _short_put(s, k, premium):       return premium - np.maximum(k - s, 0)


def _bull_call_spread(s, k_low, k_high, debit):
    return np.maximum(s - k_low, 0) - np.maximum(s - k_high, 0) - debit


def _bear_put_spread(s, k_low, k_high, debit):
    return np.maximum(k_high - s, 0) - np.maximum(k_low - s, 0) - debit


def _bull_put_spread(s, k_low, k_high, credit):
    # Sell higher-strike put, buy lower-strike put
    return credit - np.maximum(k_high - s, 0) + np.maximum(k_low - s, 0)


def _bear_call_spread(s, k_low, k_high, credit):
    return credit - np.maximum(s - k_low, 0) + np.maximum(s - k_high, 0)


def _long_straddle(s, k, premium):
    return np.maximum(s - k, 0) + np.maximum(k - s, 0) - premium


def _long_strangle(s, k_put, k_call, premium):
    return np.maximum(s - k_call, 0) + np.maximum(k_put - s, 0) - premium


def _iron_condor(s, k_put_long, k_put_short, k_call_short, k_call_long, credit):
    # Short put spread + short call spread
    short_put = -np.maximum(k_put_short - s, 0)
    long_put = np.maximum(k_put_long - s, 0)
    short_call = -np.maximum(s - k_call_short, 0)
    long_call = np.maximum(s - k_call_long, 0)
    return credit + short_put + long_put + short_call + long_call


def _covered_call(s, entry, k, premium):
    # Long stock + short call
    return (s - entry) - np.maximum(s - k, 0) + premium


def _cash_secured_put(s, k, premium):
    # Short put with cash collateral
    return premium - np.maximum(k - s, 0)


def _calendar_spread(s, k, debit, vol_factor=0.6):
    """Approximate: at near-leg expiry, far leg retains some extrinsic value.

    vol_factor (0-1) crudely models residual extrinsic value of the far call.
    Real-world payoff depends on IV at expiry — this is illustrative only.
    """
    intrinsic_short = np.maximum(s - k, 0)
    # Assume far leg's value ≈ residual time value + intrinsic
    extrinsic_residual = vol_factor * np.exp(-((s - k) ** 2) / (2 * (k * 0.05) ** 2)) * (debit * 0.7)
    far_value = np.maximum(s - k, 0) + extrinsic_residual
    short_call_value = -intrinsic_short
    return far_value + short_call_value - debit


# ── Strategy registry ────────────────────────────────────────

STRATEGIES = {
    "Long Call": Strategy(
        name="Long Call",
        short_desc="Buy a call. Profit if stock rises above strike + premium.",
        when_to_use="Bullish + IV is cheap + clear catalyst soon",
        iv_bias="cheap",
        direction="bullish",
        delta="long",
        theta="negative",
        vega="long",
        max_profit="Unlimited",
        max_loss="Premium paid",
        payoff=lambda s, p: _long_call(s, p["strike"], p["premium"]),
    ),
    "Long Put": Strategy(
        name="Long Put",
        short_desc="Buy a put. Profit if stock falls below strike − premium.",
        when_to_use="Bearish + IV is cheap + clear catalyst soon",
        iv_bias="cheap",
        direction="bearish",
        delta="short",
        theta="negative",
        vega="long",
        max_profit="Strike − premium (down to $0)",
        max_loss="Premium paid",
        payoff=lambda s, p: _long_put(s, p["strike"], p["premium"]),
    ),
    "Bull Call Spread": Strategy(
        name="Bull Call Spread (debit)",
        short_desc="Buy lower-strike call, sell higher-strike call.",
        when_to_use="Moderately bullish + IV neutral + want capped cost",
        iv_bias="neutral",
        direction="bullish",
        delta="long",
        theta="small",
        vega="small",
        max_profit="Width of spread − debit",
        max_loss="Debit paid",
        payoff=lambda s, p: _bull_call_spread(s, p["k_low"], p["k_high"], p["debit"]),
    ),
    "Bear Put Spread": Strategy(
        name="Bear Put Spread (debit)",
        short_desc="Buy higher-strike put, sell lower-strike put.",
        when_to_use="Moderately bearish + IV neutral + want capped cost",
        iv_bias="neutral",
        direction="bearish",
        delta="short",
        theta="small",
        vega="small",
        max_profit="Width of spread − debit",
        max_loss="Debit paid",
        payoff=lambda s, p: _bear_put_spread(s, p["k_low"], p["k_high"], p["debit"]),
    ),
    "Bull Put Spread": Strategy(
        name="Bull Put Spread (credit)",
        short_desc="Sell higher-strike put, buy lower-strike put.",
        when_to_use="Mildly bullish or neutral + IV is expensive",
        iv_bias="expensive",
        direction="bullish",
        delta="long",
        theta="positive",
        vega="short",
        max_profit="Credit received",
        max_loss="Width − credit",
        payoff=lambda s, p: _bull_put_spread(s, p["k_low"], p["k_high"], p["credit"]),
    ),
    "Bear Call Spread": Strategy(
        name="Bear Call Spread (credit)",
        short_desc="Sell lower-strike call, buy higher-strike call.",
        when_to_use="Mildly bearish or neutral + IV is expensive",
        iv_bias="expensive",
        direction="bearish",
        delta="short",
        theta="positive",
        vega="short",
        max_profit="Credit received",
        max_loss="Width − credit",
        payoff=lambda s, p: _bear_call_spread(s, p["k_low"], p["k_high"], p["credit"]),
    ),
    "Iron Condor": Strategy(
        name="Iron Condor",
        short_desc="Short put spread + short call spread, defined risk.",
        when_to_use="Range-bound + IV is expensive + you want theta",
        iv_bias="expensive",
        direction="neutral",
        delta="neutral",
        theta="positive",
        vega="short",
        max_profit="Net credit",
        max_loss="Wing width − credit (each side)",
        payoff=lambda s, p: _iron_condor(
            s, p["k_put_long"], p["k_put_short"],
            p["k_call_short"], p["k_call_long"], p["credit"]
        ),
    ),
    "Long Straddle": Strategy(
        name="Long Straddle",
        short_desc="Buy ATM call + ATM put. Profit on big moves either way.",
        when_to_use="Big move expected + IV is cheap + earnings/event soon",
        iv_bias="cheap",
        direction="neutral",
        delta="neutral",
        theta="negative",
        vega="long",
        max_profit="Unlimited (up) / strike−premium (down)",
        max_loss="Total premium paid",
        payoff=lambda s, p: _long_straddle(s, p["strike"], p["premium"]),
    ),
    "Long Strangle": Strategy(
        name="Long Strangle",
        short_desc="Buy OTM call + OTM put. Cheaper than straddle, needs bigger move.",
        when_to_use="Big move expected + IV is cheap + want lower cost",
        iv_bias="cheap",
        direction="neutral",
        delta="neutral",
        theta="negative",
        vega="long",
        max_profit="Unlimited (up) / put strike−premium (down)",
        max_loss="Total premium paid",
        payoff=lambda s, p: _long_strangle(s, p["k_put"], p["k_call"], p["premium"]),
    ),
    "Calendar Spread": Strategy(
        name="Calendar Spread",
        short_desc="Sell near-term option, buy same-strike longer-term option.",
        when_to_use="Sideways near-term + IV crush expected (e.g. post-earnings)",
        iv_bias="expensive (near) / cheap (far)",
        direction="neutral",
        delta="neutral",
        theta="positive",
        vega="long",
        max_profit="Difficult to compute — depends on IV at near expiry",
        max_loss="Debit paid",
        payoff=lambda s, p: _calendar_spread(s, p["strike"], p["debit"]),
    ),
    "Covered Call": Strategy(
        name="Covered Call",
        short_desc="Own 100 shares + sell 1 OTM call against them.",
        when_to_use="You own the stock + neutral-to-mildly-bullish + IV expensive",
        iv_bias="expensive",
        direction="bullish",
        delta="long (capped)",
        theta="positive",
        vega="short",
        max_profit="(strike − entry) + premium",
        max_loss="Stock can drop to $0 (offset by premium)",
        payoff=lambda s, p: _covered_call(s, p["entry"], p["strike"], p["premium"]),
    ),
    "Cash-Secured Put": Strategy(
        name="Cash-Secured Put",
        short_desc="Sell a put + hold cash to buy if assigned.",
        when_to_use="Want to own at a lower price + IV expensive",
        iv_bias="expensive",
        direction="bullish",
        delta="long",
        theta="positive",
        vega="short",
        max_profit="Premium received",
        max_loss="Strike − premium (if stock drops to $0)",
        payoff=lambda s, p: _cash_secured_put(s, p["strike"], p["premium"]),
    ),
}


# ── Scenario generation ──────────────────────────────────────

import random


def generate_scenario(rng: random.Random | None = None) -> dict:
    """Generate a random market scenario for the quiz.

    Returns a dict with iv_rank, direction_view, time_horizon, ticker, plus
    the canonical "best" strategy(ies) for the setup.
    """
    rng = rng or random.Random()

    iv_rank = rng.choice([10, 20, 30, 50, 70, 85, 95])
    iv_label = "cheap" if iv_rank <= 30 else "expensive" if iv_rank >= 70 else "neutral"

    direction = rng.choice(["bullish", "bearish", "neutral"])
    confidence = rng.choice(["strong", "mild"])
    time_horizon_days = rng.choice([3, 7, 14, 30, 45, 60])
    catalyst = rng.choice(["earnings in 3 days", "FOMC next week", "no specific catalyst",
                          "post-earnings (IV crush)", "M&A rumor"])

    ticker = rng.choice(["NVDA", "AAPL", "TSLA", "GME", "PLTR", "AMD", "COIN", "META"])
    spot = rng.choice([50, 100, 150, 200, 300])

    # Determine the "ideal" strategies for this setup
    correct = _ideal_strategies(iv_label, direction, confidence, catalyst)

    return {
        "ticker": ticker,
        "spot": spot,
        "iv_rank": iv_rank,
        "iv_label": iv_label,
        "direction": direction,
        "confidence": confidence,
        "time_horizon_days": time_horizon_days,
        "catalyst": catalyst,
        "correct_strategies": correct,
    }


def _ideal_strategies(iv_label, direction, confidence, catalyst) -> list[str]:
    """Map a scenario to which strategies are appropriate."""
    if direction == "bullish" and iv_label == "cheap" and confidence == "strong":
        return ["Long Call", "Bull Call Spread"]
    if direction == "bearish" and iv_label == "cheap" and confidence == "strong":
        return ["Long Put", "Bear Put Spread"]
    if direction == "bullish" and iv_label == "expensive":
        return ["Bull Put Spread", "Cash-Secured Put", "Covered Call"]
    if direction == "bearish" and iv_label == "expensive":
        return ["Bear Call Spread"]
    if direction == "bullish" and iv_label == "neutral":
        return ["Bull Call Spread", "Long Call"]
    if direction == "bearish" and iv_label == "neutral":
        return ["Bear Put Spread", "Long Put"]
    if direction == "neutral" and iv_label == "expensive":
        return ["Iron Condor"]
    if direction == "neutral" and iv_label == "cheap" and "earnings" in catalyst:
        return ["Long Straddle", "Long Strangle"]
    if direction == "neutral" and "post-earnings" in catalyst:
        return ["Calendar Spread", "Iron Condor"]
    if direction == "neutral" and iv_label == "cheap":
        return ["Long Straddle", "Long Strangle"]
    return ["Long Call"]  # fallback


def explain_unfit(strategy_name: str, scenario: dict) -> str:
    """Return a one-line reason why this strategy doesn't fit the scenario.

    Looks at IV bias and direction. Returns the most pointed mismatch first.
    """
    s = STRATEGIES[strategy_name]
    iv_label = scenario["iv_label"]
    iv_rank = scenario["iv_rank"]
    direction = scenario["direction"]
    catalyst = scenario.get("catalyst", "")

    # Direction mismatches — usually the most decisive
    if s.direction == "bullish" and direction == "bearish":
        return f"you're bearish; this profits from upside moves"
    if s.direction == "bearish" and direction == "bullish":
        return f"you're bullish; this profits from downside moves"
    if s.direction == "neutral" and direction in ("bullish", "bearish"):
        return f"this needs range-bound; you have a {direction} view — not capturing your edge"
    if s.direction in ("bullish", "bearish") and direction == "neutral":
        return f"requires a directional view; you're neutral"

    # IV bias mismatches — second most important
    if "cheap" in s.iv_bias and iv_label == "expensive":
        return f"needs cheap vol to buy premium; IV rank {iv_rank} means you'd overpay"
    if "expensive" in s.iv_bias and iv_label == "cheap":
        return f"needs rich vol to sell premium; IV rank {iv_rank} means thin credit"

    # Catalyst mismatch
    if strategy_name == "Calendar Spread" and "post-earnings" not in catalyst:
        return "best for IV crush events; no IV crush expected here"
    if strategy_name in ("Long Straddle", "Long Strangle") and direction in ("bullish", "bearish"):
        return "wastes premium on the side that's against your view"

    # Position-required strategies
    if strategy_name == "Covered Call":
        return "requires owning 100 shares already; not a fresh-entry play"
    if strategy_name == "Cash-Secured Put":
        if direction == "bearish":
            return "you'd be obligated to buy on a drop you expect — wrong side"
        return "fits if you want to own at a lower price; otherwise capital-inefficient"

    # Fallback — strategy is plausible but not optimal
    return "plausible, but the right answer above is tighter to your trigger"
