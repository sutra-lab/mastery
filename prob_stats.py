"""Probability & statistics utilities for the mastery learning tools.

Pure math — no I/O, no Streamlit. Used by the Kelly, Variance, and Bayes pages.
"""
from __future__ import annotations

import numpy as np


# ── Kelly criterion ──────────────────────────────────────────

def kelly_fraction(win_prob: float, win_amount: float, loss_amount: float) -> float:
    """Optimal Kelly bet fraction.

    win_prob: probability of winning (0..1)
    win_amount: profit per $1 bet on a win (e.g., 1.0 = +100% return)
    loss_amount: loss per $1 bet on a loss (e.g., 1.0 = -100% return)

    Formula: f* = (p*b - q) / b  where b = win/loss, p = win_prob, q = 1-p
    Equivalent: f* = p/loss_amount - (1-p)/win_amount  with sign convention

    Returns the fraction of bankroll to wager. Negative = no bet (negative EV).
    Capped at 1.0 (never bet more than 100% of bankroll).
    """
    if loss_amount <= 0:
        return 0.0
    p = max(0.0, min(1.0, win_prob))
    q = 1.0 - p
    b = win_amount / loss_amount
    if b <= 0:
        return 0.0
    f = (p * b - q) / b
    return max(-1.0, min(1.0, f))


def expected_value_per_bet(win_prob: float, win_amount: float, loss_amount: float) -> float:
    """Expected profit per $1 wagered (not per $1 of bankroll)."""
    return win_prob * win_amount - (1 - win_prob) * loss_amount


def simulate_kelly(
    win_prob: float,
    win_amount: float,
    loss_amount: float,
    bet_fraction: float,
    n_trades: int,
    n_paths: int,
    starting_bankroll: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate n_paths bankroll paths over n_trades.

    Returns ndarray of shape (n_paths, n_trades + 1).
    Each path tracks bankroll over time.
    Bet sizing: each trade bets `bet_fraction * current_bankroll`.
    Bust handling: if bankroll falls to 0 or below, it stays there.
    """
    rng = np.random.default_rng(seed)
    paths = np.zeros((n_paths, n_trades + 1))
    paths[:, 0] = starting_bankroll
    wins = rng.random((n_paths, n_trades)) < win_prob

    for t in range(n_trades):
        bet = paths[:, t] * bet_fraction
        bet = np.where(paths[:, t] > 0, bet, 0)  # busted paths stay busted
        outcome = np.where(wins[:, t], win_amount, -loss_amount)
        paths[:, t + 1] = np.maximum(paths[:, t] + bet * outcome, 0)
    return paths


# ── Variance simulator ───────────────────────────────────────

def simulate_strategy(
    win_prob: float,
    win_amount: float,
    loss_amount: float,
    n_trades: int,
    n_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate n_paths × n_trades cumulative P&L sequences with constant 1-unit bets.

    Returns shape (n_paths, n_trades + 1) of cumulative P&L (signed dollars).
    """
    rng = np.random.default_rng(seed)
    wins = rng.random((n_paths, n_trades)) < win_prob
    pnl_per_trade = np.where(wins, win_amount, -loss_amount)
    cum = np.zeros((n_paths, n_trades + 1))
    cum[:, 1:] = np.cumsum(pnl_per_trade, axis=1)
    return cum


def max_drawdown(path: np.ndarray) -> float:
    """Largest peak-to-trough drop in a single path (absolute units)."""
    if len(path) == 0:
        return 0.0
    running_max = np.maximum.accumulate(path)
    drawdowns = path - running_max
    return abs(drawdowns.min())


def longest_losing_streak(path: np.ndarray) -> int:
    """Longest consecutive run of trade-losses in a P&L path.

    Path is cumulative — we infer per-trade P&L from differences.
    """
    if len(path) < 2:
        return 0
    trade_pnl = np.diff(path)
    losses = trade_pnl < 0
    longest = current = 0
    for l in losses:
        if l:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def trades_for_significance(win_prob: float, baseline: float = 0.5,
                             confidence: float = 0.95) -> int:
    """How many trades to demonstrate edge with given confidence?

    Uses normal approximation. For a binomial with true p, we want enough
    samples that the (1-confidence) lower bound exceeds baseline.
    """
    if win_prob <= baseline:
        return -1  # no edge
    from scipy.stats import norm
    z = norm.ppf(confidence)
    p = win_prob
    p0 = baseline
    # Approximate sample size: n = (z * sqrt(p(1-p)) / (p - p0))^2
    n = (z * np.sqrt(p * (1 - p)) / (p - p0)) ** 2
    return int(np.ceil(n))


# ── Bayesian updating ────────────────────────────────────────

def bayes_update(prior: float, likelihood_ratio: float) -> float:
    """Update prior using a single likelihood ratio.

    LR = P(evidence | hypothesis) / P(evidence | ~hypothesis).
    LR > 1 → evidence supports hypothesis; LR < 1 → evidence against.

    Conversion through odds:
      prior_odds = prior / (1 - prior)
      posterior_odds = prior_odds * LR
      posterior = posterior_odds / (1 + posterior_odds)
    """
    p = max(1e-9, min(1 - 1e-9, prior))
    prior_odds = p / (1 - p)
    posterior_odds = prior_odds * likelihood_ratio
    return posterior_odds / (1 + posterior_odds)


def bayes_chain(prior: float, likelihood_ratios: list[float]) -> list[float]:
    """Apply a sequence of independent Bayes updates, return posterior at each step.

    Returns: [prior, posterior_after_evidence_1, ..., posterior_after_evidence_n]
    """
    out = [prior]
    p = prior
    for lr in likelihood_ratios:
        p = bayes_update(p, lr)
        out.append(p)
    return out
