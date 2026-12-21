import math
import pytest
from optionlib import bsm_greeks, bsm_price, implied_vol, OptionValidationError, NoImpliedVolError

P = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


def test_textbook_call_value():
    assert bsm_price(**P) == pytest.approx(10.4505835722, abs=1e-8)  # Hull-style reference


def test_textbook_put_value():
    assert bsm_price(**P, kind="put") == pytest.approx(5.5735260223, abs=1e-8)


@pytest.mark.parametrize("K", [70, 90, 100, 120, 150])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(K, q):
    p = dict(P, K=K)
    c, pu = bsm_price(**p, kind="call", q=q), bsm_price(**p, kind="put", q=q)
    assert c - pu == pytest.approx(p["S"] * math.exp(-q * p["T"]) - K * math.exp(-p["r"] * p["T"]), abs=1e-10)


@pytest.mark.parametrize("K", [60, 100, 140])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_price_bounds(K, kind):
    v = bsm_price(**dict(P, K=K), kind=kind)
    df = math.exp(-P["r"] * P["T"])
    lo = max(P["S"] - K * df, 0) if kind == "call" else max(K * df - P["S"], 0)
    hi = P["S"] if kind == "call" else K * df
    assert lo - 1e-12 <= v <= hi + 1e-12


def test_expiry_returns_intrinsic():
    assert bsm_price(110, 100, 0, 0.05, 0.2) == 10.0
    assert bsm_price(110, 100, 0, 0.05, 0.2, "put") == 0.0


def test_low_vol_limit_call_itm():
    assert bsm_price(120, 100, 1, 0.05, 1e-6) == pytest.approx(120 - 100 * math.exp(-0.05), abs=1e-6)


def test_high_vol_limit_call_approaches_spot():
    assert bsm_price(100, 100, 1, 0.0, 5.0) > 98.0


def test_deep_itm_call_delta_one():
    assert bsm_greeks(300, 100, 0.5, 0.02, 0.2)["delta"] == pytest.approx(1.0, abs=1e-8)


def test_call_price_monotone_in_sigma():
    vs = [bsm_price(**dict(P, sigma=s)) for s in (0.1, 0.2, 0.3, 0.4)]
    assert vs == sorted(vs)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_greeks_match_finite_differences(kind, q):
    g = bsm_greeks(**P, kind=kind, q=q)
    f = lambda **kw: bsm_price(**{**P, **kw}, kind=kind, q=q)
    h = 1e-4
    assert g["delta"] == pytest.approx((f(S=100 + h) - f(S=100 - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((f(S=100 + h) - 2 * f() + f(S=100 - h)) / h ** 2, abs=1e-5)
    assert g["vega"] == pytest.approx((f(sigma=0.2 + h) - f(sigma=0.2 - h)) / (2 * h), abs=1e-5)
    assert g["rho"] == pytest.approx((f(r=0.05 + h) - f(r=0.05 - h)) / (2 * h), abs=1e-5)
    assert g["theta"] == pytest.approx(-(f(T=1 + h) - f(T=1 - h)) / (2 * h), abs=1e-5)


def test_call_put_delta_relation():
    assert bsm_greeks(**P)["delta"] - bsm_greeks(**P, kind="put")["delta"] == pytest.approx(1.0)


def test_gamma_vega_same_for_call_put():
    a, b = bsm_greeks(**P), bsm_greeks(**P, kind="put")
    assert a["gamma"] == pytest.approx(b["gamma"]) and a["vega"] == pytest.approx(b["vega"])


@pytest.mark.parametrize("method", ["brent", "newton"])
@pytest.mark.parametrize("sig", [0.05, 0.2, 0.6, 1.5])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_round_trip(method, sig, kind):
    px = bsm_price(100, 110, 0.75, 0.03, sig, kind, 0.01)
    assert implied_vol(px, 100, 110, 0.75, 0.03, kind, 0.01, method=method) == pytest.approx(sig, abs=1e-6)


def test_implied_vol_below_intrinsic_raises():
    with pytest.raises(NoImpliedVolError):
        implied_vol(1.0, 120, 100, 1, 0.05)


def test_implied_vol_above_upper_bound_raises():
    with pytest.raises(NoImpliedVolError):
        implied_vol(101.0, 100, 100, 1, 0.05)


def test_implied_vol_bad_method():
    with pytest.raises(OptionValidationError):
        implied_vol(10, 100, 100, 1, 0.05, method="secant")


@pytest.mark.parametrize("kw", [dict(S=-1), dict(K=0), dict(T=-0.1), dict(sigma=0.0),
                                dict(sigma=float("nan")), dict(S="100"), dict(r=float("inf")),
                                dict(kind="straddle")])
def test_bsm_invalid_inputs(kw):
    with pytest.raises(OptionValidationError):
        bsm_price(**{**P, **kw})


def test_greeks_reject_zero_T():
    with pytest.raises(OptionValidationError):
        bsm_greeks(**dict(P, T=0))


def test_validation_error_is_valueerror():
    assert issubclass(OptionValidationError, ValueError)
