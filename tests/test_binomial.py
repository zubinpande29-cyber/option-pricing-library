import pytest
from optionlib import bsm_price, crr_price, OptionValidationError

P = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_converges_to_bsm(kind):
    assert crr_price(**P, n=2000, kind=kind) == pytest.approx(bsm_price(**P, kind=kind), abs=0.01)


def test_convergence_error_shrinks():
    ref = bsm_price(**P)
    e = [abs(crr_price(**P, n=n) - ref) for n in (25, 100, 400, 1600)]
    assert e[-1] < e[0] and e[-1] < 0.01


@pytest.mark.parametrize("K", [80, 100, 120])
def test_european_converges_various_strikes_with_dividend(K):
    p = dict(P, K=K)
    assert crr_price(**p, n=1500, q=0.03) == pytest.approx(bsm_price(**p, q=0.03), abs=0.015)


@pytest.mark.parametrize("K", [80, 100, 120])
def test_american_put_at_least_european(K):
    p = dict(P, K=K)
    assert crr_price(**p, n=300, kind="put", american=True) >= crr_price(**p, n=300, kind="put") - 1e-12


def test_american_put_early_exercise_premium():
    a = crr_price(100, 110, 1, 0.08, 0.2, n=500, kind="put", american=True)
    e = crr_price(100, 110, 1, 0.08, 0.2, n=500, kind="put")
    assert a - e > 0.1


def test_american_call_no_dividend_equals_european():
    assert crr_price(**P, n=400, american=True) == pytest.approx(crr_price(**P, n=400), abs=1e-10)


def test_american_call_with_dividend_has_premium():
    p = dict(S=100, K=90, T=1, r=0.02, sigma=0.2)
    assert crr_price(**p, n=400, q=0.08, american=True) > crr_price(**p, n=400, q=0.08) + 0.01


def test_american_put_above_intrinsic():
    assert crr_price(80, 100, 1, 0.05, 0.2, n=200, kind="put", american=True) >= 20.0 - 1e-12


def test_american_put_known_value():
    # S=K=100,r=5%,sigma=20%,T=1 American put ~ 6.09 (published binomial benchmarks)
    assert crr_price(**P, n=2000, kind="put", american=True) == pytest.approx(6.09, abs=0.02)


def test_single_step_tree_hand_calc():
    import math
    u = math.exp(0.2); d = 1 / u; p = (math.exp(0.05) - d) / (u - d)
    exp = math.exp(-0.05) * p * (100 * u - 100)
    assert crr_price(**P, n=1) == pytest.approx(exp)


@pytest.mark.parametrize("kw", [dict(n=0), dict(n=2.5), dict(sigma=-1), dict(kind="x")])
def test_crr_invalid(kw):
    with pytest.raises(OptionValidationError):
        crr_price(**{**P, **kw})


def test_crr_bad_probability():
    with pytest.raises(OptionValidationError):
        crr_price(100, 100, 5.0, 0.9, 0.05, n=2)
