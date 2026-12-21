"""Monte Carlo pricing under GBM with antithetic variates and standard errors."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .errors import OptionValidationError
from .validation import check_int, check_kind, check_market


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo estimate: price, standard error, and 95% CI."""
    price: float
    stderr: float
    n_paths: int

    @property
    def ci95(self) -> Tuple[float, float]:
        return (self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr)


def _finish(payoff: np.ndarray, disc: float, antithetic: bool, n_paths: int) -> MCResult:
    if antithetic:                      # average each (Z, -Z) pair first: pairs are the iid units
        payoff = 0.5 * (payoff[: len(payoff) // 2] + payoff[len(payoff) // 2:])
    m = len(payoff)
    se = disc * payoff.std(ddof=1) / math.sqrt(m)
    return MCResult(float(disc * payoff.mean()), float(se), n_paths)


def _normals(n_paths: int, shape_tail: Tuple[int, ...], antithetic: bool, seed: Optional[int]):
    rng = np.random.default_rng(seed)
    if antithetic:
        if n_paths % 2:
            raise OptionValidationError("n_paths must be even when antithetic=True")
        z = rng.standard_normal((n_paths // 2,) + shape_tail)
        return np.concatenate([z, -z])
    return rng.standard_normal((n_paths,) + shape_tail)


def mc_european(S: float, K: float, T: float, r: float, sigma: float,
                kind: str = "call", q: float = 0.0, n_paths: int = 100_000,
                antithetic: bool = True, seed: Optional[int] = None) -> MCResult:
    """European option by exact one-step GBM terminal sampling."""
    kind = check_kind(kind)
    check_market(S, K, T, r, sigma, q)
    check_int("n_paths", n_paths, 2)
    z = _normals(n_paths, (), antithetic, seed)
    ST = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * z)
    payoff = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
    return _finish(payoff, math.exp(-r * T), antithetic, n_paths)


def mc_asian(S: float, K: float, T: float, r: float, sigma: float,
             kind: str = "call", q: float = 0.0, n_paths: int = 100_000, n_steps: int = 50,
             average: str = "arithmetic", antithetic: bool = True,
             seed: Optional[int] = None) -> MCResult:
    """Discretely monitored fixed-strike Asian option (average over n_steps equally spaced fixings)."""
    kind = check_kind(kind)
    check_market(S, K, T, r, sigma, q)
    check_int("n_paths", n_paths, 2)
    check_int("n_steps", n_steps)
    if average not in ("arithmetic", "geometric"):
        raise OptionValidationError(f"average must be 'arithmetic' or 'geometric', got {average!r}")
    dt = T / n_steps
    z = _normals(n_paths, (n_steps,), antithetic, seed)
    logret = (r - q - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * z
    logS = math.log(S) + np.cumsum(logret, axis=1)
    avg = np.exp(logS).mean(axis=1) if average == "arithmetic" else np.exp(logS.mean(axis=1))
    payoff = np.maximum(avg - K, 0.0) if kind == "call" else np.maximum(K - avg, 0.0)
    return _finish(payoff, math.exp(-r * T), antithetic, n_paths)


def geometric_asian_price(S: float, K: float, T: float, r: float, sigma: float,
                          n_steps: int, kind: str = "call", q: float = 0.0) -> float:
    """Closed-form price of the discretely monitored geometric Asian (validation reference)."""
    from scipy.stats import norm
    kind = check_kind(kind)
    check_market(S, K, T, r, sigma, q)
    check_int("n_steps", n_steps)
    n = n_steps
    m = (r - q - 0.5 * sigma ** 2) * T * (n + 1) / (2 * n)
    v = sigma ** 2 * T * (n + 1) * (2 * n + 1) / (6 * n * n)
    sv = math.sqrt(v)
    d1 = (math.log(S / K) + m + v) / sv
    d2 = d1 - sv
    fwd = S * math.exp(m + 0.5 * v)
    df = math.exp(-r * T)
    if kind == "call":
        return df * (fwd * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - fwd * norm.cdf(-d1))
