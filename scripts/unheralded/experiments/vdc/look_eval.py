"""LookDcPolicy (k = 2: children valued by T V_dc): exact on the small codes, paired draws on the large codes.

Small codes use every inner action; large cells use an inner shortlist of 10
and the same pools and draws as evaluate.large, so they pair with D, DE and
cov. Usage: look_eval.py OUT small|large [workers] [ntrials]
"""
import itertools, json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def small(code, p):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import lookdc
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    P = lookdc.LookDcPolicy(tab, k=2, inner_top=None)
    others = [q for q in range(n) if q != n - 1]
    tot, t0 = 0.0, time.perf_counter()
    for bits in itertools.product([0, 1], repeat=len(others)):
        L = np.zeros(n, bool)
        L[others] = np.array(bits, bool)
        k = sum(bits)
        tot += p ** k * (1 - p) ** (len(others) - k) * U.run_trial(tab, P, L, p, trust_output=False)["success"]
    return dict(kind="small", code=code, p=p, success=tot, seconds=time.perf_counter() - t0)


def large(code, p, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import lookdc
    pool = ST._load_table(code, 3)
    ok, ts = [], []
    for l in ST._draws(code, p)[:ntrials]:
        tab = pool.copy()
        t0 = time.perf_counter()
        P = lookdc.LookDcPolicy(tab, k=2, inner_top=10, cmax=10, top_actions=10, trust_output=False)
        ok.append(int(U.run_trial(tab, P, l, p, trust_output=False)["success"]))
        ts.append(time.perf_counter() - t0)
    return dict(kind="large", code=code, p=p, ok=ok, seconds=sum(ts), per_trial=ts)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out, which = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    os.makedirs(out, exist_ok=True)
    if which == "small":
        jobs = [(small, (c, p)) for p in (0.1, 0.2, 0.3) for c in ST.small_codes()]
    else:
        nt = int(sys.argv[4]) if len(sys.argv) > 4 else 200
        jobs = [(large, (c, p, nt)) for p in (0.1, 0.2, 0.3) for c in sorted(ST.large_codes())]
    fn = lambda f, a: f"{out}/{f.__name__}_{a[0].replace(' ', '_')}_{a[1]}.json"
    jobs = [(f, a) for f, a in jobs if not os.path.exists(fn(f, a))]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        futs = [(f, a, ex.submit(f, *a)) for f, a in jobs]
        for f, a, fu in futs:
            try:
                r = fu.result()
            except Exception as e:
                print("FAILED", a, repr(e), flush=True); continue
            json.dump(r, open(fn(f, a), "w"))
            print(a[:2], r.get("success", np.mean(r.get("ok", [0]))), round(r["seconds"]), "s", flush=True)
