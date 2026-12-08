"""k1 with conflict-discounted coverage: exact on the small codes, static pools on the large ones."""
import itertools, json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def small(code, p, clam):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import ccov
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    P = ccov.ConflictCovPolicy(tab, clam=clam)
    others = [q for q in range(n) if q != n - 1]
    tot, t0 = 0.0, time.perf_counter()
    for bits in itertools.product([0, 1], repeat=len(others)):
        L = np.zeros(n, bool)
        L[others] = np.array(bits, bool)
        k = sum(bits)
        tot += p ** k * (1 - p) ** (len(others) - k) * U.run_trial(tab, P, L, p, trust_output=False)["success"]
    return dict(kind="small", code=code, p=p, clam=clam, success=tot, seconds=time.perf_counter() - t0)


def large(code, p, clam, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import ccov
    pool = ST._load_table(code, 3)
    ok, t0 = [], time.perf_counter()
    for l in ST._draws(code, p)[:ntrials]:
        tab = pool.copy()
        P = ccov.ConflictCovPolicy(tab, clam=clam, top_actions=10, trust_output=False)
        ok.append(int(U.run_trial(tab, P, l, p, trust_output=False)["success"]))
    return dict(kind="large", code=code, p=p, clam=clam, ok=ok, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    jobs = [(large, ("square(5,5)", 0.2, 1.0, 50))]                      # sanity: must equal stored cov
    for clam in (0.5, 0.0):
        jobs += [(large, (c, p, clam, 200)) for p in (0.1, 0.2, 0.3) for c in sorted(ST.large_codes())]
        jobs += [(small, (c, p, clam)) for p in (0.1, 0.2, 0.3) for c in ST.small_codes()]
    with ProcessPoolExecutor(3) as ex:
        futs = [(a, ex.submit(f, *a)) for f, a in jobs]
        for a, fu in futs:
            try:
                r = fu.result()
            except Exception as e:
                print("FAILED", a, repr(e), flush=True); continue
            name = f"{r['kind']}_{a[0].replace(' ', '_')}_{a[1]}_lam{a[2]}" + ("_sanity" if r["kind"] == "large" and len(r["ok"]) == 50 else "") + ".json"
            json.dump(r, open(f"{out}/{name}", "w"))
            print(a[:3], r.get("success", np.mean(r.get("ok", [0]))), round(r["seconds"]), "s", flush=True)
