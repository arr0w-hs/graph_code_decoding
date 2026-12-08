"""Depth-k expectimax with cov / lpx, exact on the small codes."""
import itertools, json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def small(code, p, value, k):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import deep
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    P = deep.DeepPolicy(tab, k=k, value=value)
    others = [q for q in range(n) if q != n - 1]
    tot, t0 = 0.0, time.perf_counter()
    for bits in itertools.product([0, 1], repeat=len(others)):
        L = np.zeros(n, bool)
        L[others] = np.array(bits, bool)
        kk = sum(bits)
        tot += p ** kk * (1 - p) ** (len(others) - kk) * U.run_trial(tab, P, L, p, trust_output=False)["success"]
    return dict(code=code, p=p, value=value, k=k, success=tot, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out, k, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    jobs = [(c, p, v, k) for v in ("cov", "lpx") for p in (0.1, 0.2, 0.3) for c in ST.small_codes()]
    import os.path
    jobs = [j for j in jobs if not os.path.exists(f"{out}/{j[0].replace(' ', '_')}_{j[1]}_{j[2]}_k{j[3]}.json")]
    with ProcessPoolExecutor(nw, max_tasks_per_child=1) as ex:
        futs = [(j, ex.submit(small, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{out}/{j[0].replace(' ', '_')}_{j[1]}_{j[2]}_k{j[3]}.json", "w"))
            print(j, round(r["success"], 4), round(r["seconds"]), "s", flush=True)
