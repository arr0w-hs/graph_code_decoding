"""Shrink factor c on the large codes: V_dc(S) + c * eta * (lpx - U(S)), static g=3 pools.

Same pools and draws as evaluate.large, so results pair with its DE (c = 1)
and D (c = 0) runs and with the cov/lpx baselines. Usage: clarge.py OUT [workers].
"""
CS = (0.5, 0.75)
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def large(code, p, c, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (5 << 30, 5 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdcfast
    pool = ST._load_table(code, 3)
    ok, t0 = [], time.perf_counter()
    for l in ST._draws(code, p)[:ntrials]:
        tab = pool.copy()
        P = vdcfast.FastDcPolicy(tab, how="shrink", c=c, cmax=10, top_actions=10, trust_output=False)
        ok.append(int(U.run_trial(tab, P, l, p, trust_output=False)["success"]))
    return dict(kind="large", code=code, p=p, c=c, ok=ok, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fn = lambda a: f"{out}/large_{a[0].replace(' ', '_')}_{a[1]}_{a[2]}.json"
    jobs = [(code, p, c, 200) for c in CS for p in (0.1, 0.2, 0.3) for code in sorted(ST.large_codes())]
    jobs = [a for a in jobs if not os.path.exists(fn(a))]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, max_tasks_per_child=1) as ex:
        futs = [(a, ex.submit(large, *a)) for a in jobs]
        for a, fu in futs:
            try:
                r = fu.result()
            except Exception as e:
                print("FAILED", a, repr(e), flush=True); continue
            json.dump(r, open(fn(a), "w"))
            print(a[:3], np.mean(r["ok"]), round(r["seconds"]), "s", flush=True)
