"""Small codes with sampled pools: does cov beat lpx when the pool is a sample?

Pools are built as for the large codes (build_pool_cc, 20000 iterations,
lightest `limit` pairs), with the small study's fixed output qubit n-1. For
each pool, k1-cov, k1-lpx and the exact optimum within the pool are evaluated
exactly over all loss patterns (strict convention, g=3).
"""
import contextlib, io, itertools, json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def job(code, kind, limit):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import rollout as VR
    from gcd.unheralded import core as U
    from gcd.sampling.canteaut_chabaud import build_pool_cc
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    t0 = time.perf_counter()
    full_tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    full = len(full_tab)
    if kind == "cc":
        with contextlib.redirect_stdout(io.StringIO()):
            pool = build_pool_cc(T, ST.G, target_qubit=n - 1, iters=20000, rng=0)
        tab = U.OperatorTable.from_pool(pool, ST.G, n - 1, limit=limit)
    else:
        if kind == "light":
            idx = np.argsort(full_tab.weights, kind="stable")[:limit]
        else:
            idx = np.sort(np.random.default_rng(0).choice(full, min(limit, full), replace=False))
        tab = U.OperatorTable(full_tab.xs[idx], full_tab.zs[idx], n, ST.G, n - 1)
    others = [q for q in range(n) if q != n - 1]
    out = dict(code=code, kind=kind, limit=limit, pool=len(tab), full=full, res={})
    for p in (0.1, 0.2, 0.3):
        r = {"optimum": U.exact_optimum(tab, p, trust_output=False, exact_done=True)[0]}
        for v in ("cov", "lpx"):
            P = VR.RolloutValuePolicy(tab, k=1, value=v)
            tot = 0.0
            for bits in itertools.product([0, 1], repeat=len(others)):
                L = np.zeros(n, bool)
                L[others] = np.array(bits, bool)
                k = sum(bits)
                tot += p ** k * (1 - p) ** (len(others) - k) * U.run_trial(tab, P, L, p, trust_output=False)["success"]
            r[v] = tot
        out["res"][str(p)] = r
    out["seconds"] = time.perf_counter() - t0
    return out


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    dest = sys.argv[1]
    jobs = [(c, k, lim) for k in ("light", "rand") for lim in (1500, 200) for c in ST.small_codes()]
    jobs += [(c, "cc", 1500) for c in ST.small_codes()]
    import os.path
    jobs = [j for j in jobs if not os.path.exists(f"{dest}/{j[0].replace(' ', '_')}_{j[1]}_{j[2]}.json")]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, max_tasks_per_child=1) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{dest}/{j[0].replace(' ', '_')}_{j[1]}_{j[2]}.json", "w"))
            print(j, f"pool {r['pool']} of {r['full']}", round(r["seconds"]), "s", flush=True)
