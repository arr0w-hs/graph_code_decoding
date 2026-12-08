"""Shrink factor c: exact small-code success of V_dc(S) + c * eta * (lpx - U(S)), eta = V_dc(S)/U(S).

c = 0 is V_dc, c = 1 is lpx * V_dc/U. Tells whether the credit for routes
outside S helps as a value estimate (best c < 1) or as a ranking device
(best c >= 1). Usage: csweep.py OUT [workers].
"""
CS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
import itertools, json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def small(code, p, c):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (5 << 30, 5 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdcfast
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    P = vdcfast.FastDcPolicy(tab, how="shrink", c=c)
    others = [q for q in range(n) if q != n - 1]
    tot, t0 = 0.0, time.perf_counter()
    for bits in itertools.product([0, 1], repeat=len(others)):
        L = np.zeros(n, bool)
        L[others] = np.array(bits, bool)
        k = sum(bits)
        tot += p ** k * (1 - p) ** (len(others) - k) * U.run_trial(tab, P, L, p, trust_output=False)["success"]
    return dict(code=code, p=p, c=c, success=tot, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fn = lambda a: f"{out}/{a[0].replace(' ', '_')}_{a[1]}_{a[2]}.json"
    jobs = [(code, p, c) for c in CS for p in (0.1, 0.2, 0.3) for code in ST.small_codes()]
    jobs = [a for a in jobs if not os.path.exists(fn(a))]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, max_tasks_per_child=1) as ex:
        futs = [(a, ex.submit(small, *a)) for a in jobs]
        for a, fu in futs:
            try:
                r = fu.result()
            except Exception as e:
                print("FAILED", a, repr(e), flush=True); continue
            json.dump(r, open(fn(a), "w"))
            print(a, round(r["success"], 6), round(r["seconds"]), "s", flush=True)
