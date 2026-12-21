import math
import numpy as np
import pytest
from optionlib import bsm_price, mc_asian, mc_european, OptionValidationError
from optionlib.montecarlo import geometric_asian_price

P = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("anti", [True, False])
def test_mc_european_within_ci_of_bsm(kind, anti):
    res = mc_european(**P, kind=kind, n_paths=400_000, antithetic=anti, seed=7)
    lo, hi = res.ci95
    assert lo - res.stderr <= bsm_price(**P, kind=kind) <= hi + res.stderr  # 3-sigma-wide guard


def test_mc_reproducible_with_seed():
    assert mc_european(**P, seed=1).price == mc_european(**P, seed=1).price


def test_mc_different_seed_differs():
    assert mc_european(**P, seed=1).price != mc_european(**P, seed=2).price


def test_stderr_shrinks_like_sqrt_n():
    a = mc_european(**P, n_paths=20_000, seed=3).stderr
    b = mc_european(**P, n_paths=320_000, seed=3).stderr
    assert a / b == pytest.approx(4.0, rel=0.25)


def test_antithetic_reduces_stderr_for_call():
    on = mc_european(**P, n_paths=200_000, seed=5, antithetic=True).stderr
    off = mc_european(**P, n_paths=200_000, seed=5, antithetic=False).stderr
    assert on < off


def test_ci_coverage_over_many_seeds():
    ref = bsm_price(**P)
    hits = sum(mc_european(**P, n_paths=20_000, seed=s).ci95[0] <= ref <= mc_european(**P, n_paths=20_000, seed=s).ci95[1]
               for s in range(100))
    assert 88 <= hits <= 100


def test_mc_result_ci_ordering():
    r = mc_european(**P, seed=0)
    assert r.ci95[0] < r.price < r.ci95[1] and r.n_paths == 100_000


@pytest.mark.parametrize("kind", ["call", "put"])
def test_geometric_asian_mc_matches_closed_form(kind):
    res = mc_asian(**P, kind=kind, n_paths=400_000, n_steps=12, average="geometric", seed=11)
    ref = geometric_asian_price(**P, n_steps=12, kind=kind)
    assert abs(res.price - ref) < 3.5 * res.stderr


def test_geometric_asian_one_step_equals_bsm():
    assert geometric_asian_price(**P, n_steps=1) == pytest.approx(bsm_price(**P))


def test_asian_call_cheaper_than_european():
    a = mc_asian(**P, n_paths=200_000, seed=2).price
    assert a < bsm_price(**P)


def test_arithmetic_at_least_geometric_asian_call():
    a = mc_asian(**P, n_paths=200_000, n_steps=20, seed=4)
    g = mc_asian(**P, n_paths=200_000, n_steps=20, average="geometric", seed=4)
    assert a.price >= g.price - 1e-9


def test_asian_single_step_matches_european():
    res = mc_asian(**P, n_paths=400_000, n_steps=1, seed=9)
    assert abs(res.price - bsm_price(**P)) < 3.5 * res.stderr


@pytest.mark.parametrize("kw", [dict(n_paths=1), dict(n_paths=101), dict(seed=None, n_paths=-4),
                                dict(kind="foo"), dict(sigma=0)])
def test_mc_european_invalid(kw):
    with pytest.raises(OptionValidationError):
        mc_european(**{**P, **kw})


@pytest.mark.parametrize("kw", [dict(n_steps=0), dict(average="harmonic"), dict(n_paths=7)])
def test_mc_asian_invalid(kw):
    with pytest.raises(OptionValidationError):
        mc_asian(**{**P, **kw})


def test_public_api_imports():
    import optionlib
    assert all(hasattr(optionlib, n) for n in optionlib.__all__)
