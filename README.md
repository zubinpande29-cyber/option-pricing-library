# optionlib

Small, tested option pricing library: Black-Scholes-Merton (price, Greeks, implied vol),
Cox-Ross-Rubinstein binomial trees (European and American), and Monte Carlo (GBM, antithetic
variates, standard errors) for European and Asian options. Type-hinted, validated inputs.

## Install and test
```bash
pip install -e ".[dev]"        # src layout; deps: numpy, scipy
pytest --cov=optionlib
pip install numba matplotlib && python benchmarks/bench.py   # optional benchmark
```

## Usage
```python
from optionlib import bsm_price, bsm_greeks, implied_vol, crr_price, mc_european, mc_asian

bsm_price(100, 100, 1.0, 0.05, 0.2, kind="call")            # 10.4506
bsm_greeks(100, 100, 1.0, 0.05, 0.2)                         # delta, gamma, vega, theta, rho
implied_vol(10.45, 100, 100, 1.0, 0.05, method="newton")     # ~0.19998 (or method="brent")
crr_price(100, 100, 1.0, 0.05, 0.2, n=1000, kind="put", american=True)   # 6.0896
res = mc_european(100, 100, 1.0, 0.05, 0.2, n_paths=200_000, seed=1)
res.price, res.stderr, res.ci95
mc_asian(100, 100, 1.0, 0.05, 0.2, n_steps=50, average="arithmetic", seed=1)
```
Conventions: `q` is a continuous dividend yield; vega is per 1.00 of vol, rho per 1.00 of rate,
theta per year. Invalid input raises `OptionValidationError` (a `ValueError`); prices that break
no-arbitrage bounds raise `NoImpliedVolError`.

## Layout
`src/optionlib/{bsm,binomial,montecarlo,validation,errors}.py`, `tests/` (pytest),
`benchmarks/bench.py` (+ `results.json`), `benchmark_timings.png`.
