"""Black-Scholes-Merton (continuous dividend yield q): price, Greeks, implied vol."""
from __future__ import annotations

import math
from typing import Dict

from scipy.optimize import brentq
from scipy.stats import norm

from .errors import NoImpliedVolError, OptionValidationError
from .validation import check_kind, check_market


def _d1d2(S: float, K: float, T: float, r: float, sigma: float, q: float):
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    return d1, d1 - v


def bsm_price(S: float, K: float, T: float, r: float, sigma: float,
              kind: str = "call", q: float = 0.0) -> float:
    """European option price under Black-Scholes-Merton.

    Args:
        S: spot. K: strike. T: years to expiry (T == 0 returns intrinsic value).
        r: continuously compounded risk-free rate. sigma: annual volatility.
        kind: 'call' or 'put'. q: continuous dividend yield.
    """
    kind = check_kind(kind)
    check_market(S, K, T, r, sigma, q, allow_zero_T=True)
    if T == 0:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    df_r, df_q = math.exp(-r * T), math.exp(-q * T)
    if kind == "call":
        return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
    return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)


def bsm_greeks(S: float, K: float, T: float, r: float, sigma: float,
               kind: str = "call", q: float = 0.0) -> Dict[str, float]:
    """Analytic Greeks: delta, gamma, vega (per 1.00 vol), theta (per year), rho (per 1.00 rate)."""
    kind = check_kind(kind)
    check_market(S, K, T, r, sigma, q)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    df_r, df_q = math.exp(-r * T), math.exp(-q * T)
    pdf = norm.pdf(d1)
    gamma = df_q * pdf / (S * sigma * math.sqrt(T))
    vega = S * df_q * pdf * math.sqrt(T)
    common = -S * df_q * pdf * sigma / (2 * math.sqrt(T))
    if kind == "call":
        delta = df_q * norm.cdf(d1)
        theta = common - r * K * df_r * norm.cdf(d2) + q * S * df_q * norm.cdf(d1)
        rho = K * T * df_r * norm.cdf(d2)
    else:
        delta = -df_q * norm.cdf(-d1)
        theta = common + r * K * df_r * norm.cdf(-d2) - q * S * df_q * norm.cdf(-d1)
        rho = -K * T * df_r * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price: float, S: float, K: float, T: float, r: float,
                kind: str = "call", q: float = 0.0, method: str = "brent",
                tol: float = 1e-10, max_iter: int = 100) -> float:
    """Implied volatility from a European option price.

    method='brent' (bracketed, robust) or 'newton' (vega-based, seeded from a
    Brenner-Subrahmanyam guess, falls back to Brent if it leaves (0, 10]).
    Raises NoImpliedVolError if the price violates no-arbitrage bounds.
    """
    kind = check_kind(kind)
    check_market(S, K, T, r, 0.2, q)
    if method not in ("brent", "newton"):
        raise OptionValidationError(f"method must be 'brent' or 'newton', got {method!r}")
    if not isinstance(price, (int, float)) or not math.isfinite(price):
        raise OptionValidationError(f"price must be finite, got {price!r}")
    df_r, df_q = math.exp(-r * T), math.exp(-q * T)
    if kind == "call":
        lo, hi = max(S * df_q - K * df_r, 0.0), S * df_q
    else:
        lo, hi = max(K * df_r - S * df_q, 0.0), K * df_r
    if not (lo < price < hi):
        raise NoImpliedVolError(f"price {price} outside no-arbitrage bounds ({lo:.6g}, {hi:.6g})")

    def f(s: float) -> float:
        return bsm_price(S, K, T, r, s, kind, q) - price

    sig_lo, sig_hi = 1e-6, 10.0
    if method == "newton":
        s = min(max(math.sqrt(2 * math.pi / T) * price / S, 0.05), 5.0)
        for _ in range(max_iter):
            err = f(s)
            if abs(err) < tol:
                return s
            vega = bsm_greeks(S, K, T, r, s, kind, q)["vega"]
            if vega < 1e-12:
                break
            s -= err / vega
            if not (sig_lo < s <= sig_hi):
                break
    if f(sig_lo) * f(sig_hi) > 0:
        raise NoImpliedVolError("could not bracket an implied volatility in (1e-6, 10]")
    return brentq(f, sig_lo, sig_hi, xtol=tol, rtol=1e-12, maxiter=max_iter * 2)
