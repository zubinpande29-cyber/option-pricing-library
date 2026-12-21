"""Benchmark: pure Python vs vectorised NumPy vs numba. Run: python benchmarks/bench.py"""
import json, math, os, platform, random, time
import numpy as np
from numba import njit, prange
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.2


# ---- Monte Carlo European call (terminal GBM) ----
def mc_py(n, seed=0):
    rng = random.Random(seed)
    drift, vol, tot = (R - 0.5 * SIG ** 2) * T, SIG * math.sqrt(T), 0.0
    for _ in range(n):
        st = S * math.exp(drift + vol * rng.gauss(0.0, 1.0))
        tot += st - K if st > K else 0.0
    return math.exp(-R * T) * tot / n

def mc_np(n, seed=0):
    z = np.random.default_rng(seed).standard_normal(n)
    st = S * np.exp((R - 0.5 * SIG ** 2) * T + SIG * math.sqrt(T) * z)
    return math.exp(-R * T) * np.maximum(st - K, 0).mean()

@njit(cache=False)
def _mc_nb(n, seed):
    np.random.seed(seed)
    drift, vol, tot = (R - 0.5 * SIG ** 2) * T, SIG * math.sqrt(T), 0.0
    for _ in range(n):
        st = S * math.exp(drift + vol * np.random.standard_normal())
        if st > K:
            tot += st - K
    return math.exp(-R * T) * tot / n

@njit(parallel=True)
def _mc_nbp(n, seed):
    # per-thread seeding is not done here: parallel version is for speed only
    tot = 0.0
    drift, vol = (R - 0.5 * SIG ** 2) * T, SIG * math.sqrt(T)
    for _ in prange(n):
        st = S * math.exp(drift + vol * np.random.standard_normal())
        if st > K:
            tot += st - K
    return math.exp(-R * T) * tot / n


# ---- Batch Black-Scholes call prices ----
def bs_py(Ss, Ks, Ts, rs, sigs):
    out = []
    for s, k, t, r, sg in zip(Ss, Ks, Ts, rs, sigs):
        v = sg * math.sqrt(t)
        d1 = (math.log(s / k) + (r + 0.5 * sg * sg) * t) / v
        d2 = d1 - v
        out.append(s * 0.5 * (1 + math.erf(d1 / math.sqrt(2))) - k * math.exp(-r * t) * 0.5 * (1 + math.erf(d2 / math.sqrt(2))))
    return out

def bs_np(Ss, Ks, Ts, rs, sigs):
    v = sigs * np.sqrt(Ts)
    d1 = (np.log(Ss / Ks) + (rs + 0.5 * sigs ** 2) * Ts) / v
    return Ss * ndtr(d1) - Ks * np.exp(-rs * Ts) * ndtr(d1 - v)

@njit
def bs_nb(Ss, Ks, Ts, rs, sigs):
    out = np.empty(Ss.shape[0])
    for i in range(Ss.shape[0]):
        v = sigs[i] * math.sqrt(Ts[i])
        d1 = (math.log(Ss[i] / Ks[i]) + (rs[i] + 0.5 * sigs[i] ** 2) * Ts[i]) / v
        d2 = d1 - v
        out[i] = Ss[i] * 0.5 * (1 + math.erf(d1 / math.sqrt(2))) - Ks[i] * math.exp(-rs[i] * Ts[i]) * 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    return out

@njit(parallel=True)
def bs_nbp(Ss, Ks, Ts, rs, sigs):
    out = np.empty(Ss.shape[0])
    for i in prange(Ss.shape[0]):
        v = sigs[i] * math.sqrt(Ts[i])
        d1 = (math.log(Ss[i] / Ks[i]) + (rs[i] + 0.5 * sigs[i] ** 2) * Ts[i]) / v
        d2 = d1 - v
        out[i] = Ss[i] * 0.5 * (1 + math.erf(d1 / math.sqrt(2))) - Ks[i] * math.exp(-rs[i] * Ts[i]) * 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    return out


def best(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts)


def main():
    res = {"env": {"python": platform.python_version(), "machine": platform.machine(),
                   "numpy": np.__version__}}
    N = 1_000_000
    t0 = time.perf_counter(); _mc_nb(10, 0); _mc_nbp(10, 0); c1 = time.perf_counter() - t0
    mc = {"python": best(lambda: mc_py(N), 3), "numpy": best(lambda: mc_np(N), 5),
          "numba": best(lambda: _mc_nb(N, 0), 5), "numba_parallel": best(lambda: _mc_nbp(N, 0), 5)}
    mc_vals = {"python": mc_py(N), "numpy": mc_np(N), "numba": _mc_nb(N, 0), "numba_parallel": _mc_nbp(N, 0)}
    rng = np.random.default_rng(1)
    M = 100_000
    a = (rng.uniform(50, 150, M), rng.uniform(50, 150, M), rng.uniform(0.1, 2, M),
         rng.uniform(0, 0.08, M), rng.uniform(0.1, 0.6, M))
    lists = [x.tolist() for x in a]
    t0 = time.perf_counter(); bs_nb(*a); bs_nbp(*a); c2 = time.perf_counter() - t0
    bs = {"python": best(lambda: bs_py(*lists), 5), "numpy": best(lambda: bs_np(*a), 10),
          "numba": best(lambda: bs_nb(*a), 10), "numba_parallel": best(lambda: bs_nbp(*a), 10)}
    maxdiff = float(max(np.max(np.abs(bs_np(*a) - np.array(bs_py(*lists)))),
                        np.max(np.abs(bs_nb(*a) - bs_np(*a)))))
    res.update(mc_paths=N, bs_batch=M, mc_seconds=mc, bs_seconds=bs, mc_prices=mc_vals,
               bs_max_abs_diff_between_impls=maxdiff, numba_compile_seconds=[c1, c2],
               bs_ref_price=None)
    for name, d in (("mc", mc), ("bs", bs)):
        res[name + "_speedup_vs_python"] = {k: d["python"] / v for k, v in d.items()}
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    cols = {"python": "#888888", "numpy": "#2a7ab9", "numba": "#d9822b", "numba_parallel": "#3a9d5d"}
    for ax, d, title in ((axes[0], mc, f"Monte Carlo European call ({N:,} paths)"),
                         (axes[1], bs, f"Black-Scholes batch ({M:,} prices)")):
        ks = list(d)
        vals = [d[k] * 1000 for k in ks]
        bars = ax.bar(ks, vals, color=[cols[k] for k in ks])
        ax.set_yscale("log"); ax.set_ylabel("time (ms, log scale)"); ax.set_title(title, fontsize=10)
        for b, k, v in zip(bars, ks, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.1, f"{v:.1f} ms\n{d['python']/d[k]:.0f}x", ha="center", fontsize=8)
        ax.set_ylim(min(vals) / 3, max(vals) * 6)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Best-of-N wall time; label = speedup vs pure Python", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "..", "benchmark_timings.png"), dpi=140)

if __name__ == "__main__":
    main()
