"""Shared input validation."""
from __future__ import annotations

import math

from .errors import OptionValidationError


def check_kind(kind: str) -> str:
    """Return normalised option kind ('call' or 'put')."""
    if not isinstance(kind, str) or kind.lower() not in ("call", "put"):
        raise OptionValidationError(f"kind must be 'call' or 'put', got {kind!r}")
    return kind.lower()


def _finite(name: str, x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise OptionValidationError(f"{name} must be a finite real number, got {x!r}")
    return float(x)


def check_market(S: float, K: float, T: float, r: float, sigma: float | None, q: float,
                 allow_zero_T: bool = False) -> None:
    """Validate the standard contract/market parameters."""
    if _finite("S", S) <= 0:
        raise OptionValidationError(f"S must be > 0, got {S}")
    if _finite("K", K) <= 0:
        raise OptionValidationError(f"K must be > 0, got {K}")
    t = _finite("T", T)
    if t < 0 or (t == 0 and not allow_zero_T):
        raise OptionValidationError(f"T must be > 0, got {T}")
    _finite("r", r)
    _finite("q", q)
    if sigma is not None and _finite("sigma", sigma) <= 0:
        raise OptionValidationError(f"sigma must be > 0, got {sigma}")


def check_int(name: str, n: int, minimum: int = 1) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < minimum:
        raise OptionValidationError(f"{name} must be an integer >= {minimum}, got {n!r}")
