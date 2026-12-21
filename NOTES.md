# Option Pricing Library (optionlib)

## What it is
An installable Python package (src layout, `pyproject.toml`) implementing:
- Black-Scholes-Merton with continuous dividend yield: price, analytic Greeks (delta, gamma, vega, theta, rho), implied volatility via Brent (bracketed) or Newton (vega-based, falls back to Brent).
- CRR binomial tree, European and American, vectorised backward induction.
- Monte Carlo under GBM: European (exact terminal sampling) and discretely monitored Asian (arithmetic or geometric), antithetic variates, standard error and 95% CI. A closed-form geometric Asian is included as a validation reference for the MC engine.
- Type hints, docstrings, input validation with `OptionValidationError` / `NoImpliedVolError`.
- Benchmarks: pure Python vs NumPy vs numba.

## Scope / role
Solo project: designed the API, implemented all models, wrote the test suite, ran benchmarks, produced the chart and README.

## Results (all from real runs, Apple Silicon arm64, Python 3.13.9, numpy 2.3.5, numba 0.62.1)
- Tests: **103 passed, 0 failed** (pytest 8.4.2; parametrised: parity, no-arbitrage bounds, vol limits, Greek finite-difference checks, tree convergence, MC vs BS, error handling). Coverage (pytest-cov): **98%** overall (197 statements, 4 missed, all in `bsm.py` defensive branches: non-finite price check, two Newton bail-out `break`s, and the unbracketable-root error). MC, binomial, validation at 100%.
- BSM ATM benchmark (S=K=100, T=1, r=5%, sigma=20%): call 10.4506, delta 0.6368, gamma 0.01876, vega 37.52, theta -6.414, rho 53.23. American put (1000-step tree) 6.0896.
- CRR European error vs BS at 25/100/400/1600 steps: 0.0704 / 0.0200 / 0.00500 / 0.00125 (roughly O(1/n), quartering when n quadruples).
- Antithetic variates (200k paths, ATM call, seed 5): standard error 0.0232 vs 0.0330 without, about 30% lower (about 50% lower variance).
- Benchmark, best-of-N wall time (post-compile):
  - Monte Carlo European call, 1,000,000 paths: pure Python 587.5 ms, NumPy 22.8 ms (25.8x), numba serial 55.4 ms (10.6x), numba parallel 14.4 ms (40.8x).
  - Batch of 100,000 Black-Scholes call prices: pure Python 67.8 ms, NumPy 3.45 ms (19.6x), numba serial 3.17 ms (21.4x), numba parallel 0.82 ms (82.7x).
  - The batch implementations agree to 4e-14 max absolute difference. numba compile time about 1.3 s (MC) and 0.8 s (BS), one-off.
- Chart: `benchmark_timings.png`; raw numbers in `benchmarks/results.json`.

## Tech and methods
Python 3.13, NumPy, SciPy (Brent, normal CDF), numba (njit, prange), pytest, pytest-cov, matplotlib, PEP 484 type hints, dataclasses, pyproject/setuptools packaging (wheel build verified), Black-Scholes-Merton, binomial trees, Monte Carlo variance reduction, numerical Greeks validation.

## Status
Complete v0.1.0. Tests green, benchmark run, wheel builds. Not published to PyPI; no CI configured.

## Honest limitations
- Numba serial was slower than NumPy for Monte Carlo (55 vs 23 ms) since NumPy's vectorised RNG and exp are already fast and numba's scalar `np.random.standard_normal` is not; numba won only when parallelised. For the BS batch numba serial is only about 9% faster than NumPy.
- The numba parallel MC benchmark is not seeded per thread, so it is not reproducible; it is for timing only. The benchmark MC kernels use each language's own RNG, so prices differ by MC noise (10.464 to 10.470 vs 10.4506 true).
- The benchmark is one machine, best-of-N, single problem size; speedups will vary. The pure-Python BS loop uses `math.erf` and the NumPy one uses `scipy.special.ndtr`.
- Library `mc_asian` is NumPy-only (not numba); the arithmetic Asian has no closed form, so it is validated indirectly (single-step equals European, arithmetic >= geometric, geometric matches closed form).
- No stochastic vol, discrete dividends, barrier or other exotics; scalar API (not vectorised across contracts); CRR trees are O(n^2); Greeks for American options and MC Greeks are not implemented; Newton implied vol may fall back to Brent.
- Tests use fixed seeds; the MC-within-CI tests use a slightly widened (about 3 sigma) band to avoid flakiness.
