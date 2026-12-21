"""Cox-Ross-Rubinstein binomial tree (European and American)."""
from __future__ import annotations

import math

import numpy as np

from .errors import OptionValidationError
from .validation import check_int, check_kind, check_market


def crr_price(S: float, K: float, T: float, r: float, sigma: float, n: int = 500,
              kind: str = "call", american: bool = False, q: float = 0.0) -> float:
    """CRR tree price with n steps (vectorised backward induction, O(n^2) time, O(n) memory)."""
    kind = check_kind(kind)
    check_market(S, K, T, r, sigma, q)
    check_int("n", n)
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise OptionValidationError(
            f"risk-neutral probability {p:.4f} outside (0,1); increase n or check r, q, sigma")
    disc = math.exp(-r * dt)
    j = np.arange(n + 1)
    ST = S * u ** (n - j) * d ** j          # node j = j down-moves
    sign = 1.0 if kind == "call" else -1.0
    V = np.maximum(sign * (ST - K), 0.0)
    for step in range(n - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            jj = np.arange(step + 1)
            Sn = S * u ** (step - jj) * d ** jj
            V = np.maximum(V, sign * (Sn - K))
    return float(V[0])
