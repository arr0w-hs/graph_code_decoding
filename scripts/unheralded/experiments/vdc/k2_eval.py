"""Depth-2 rollout with a plain leaf value (cov, lpx) on the large codes: the baseline for LookDcPolicy.

Same search shape as look_eval.large (10 shortlisted actions, best of 10
inner actions per branch) and the same pools and draws, so only the leaf
value differs. Each cell is written as soon as it finishes.
Usage: k2_eval.py OUT VALUE [workers] [ntrials]
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def large(code, p, value, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded import rollout as VR
    pool = ST._load_table(code, 3)
    ok, ts = [], []
    for l in ST._draws(code, p)[:ntrials]:
        tab = pool.copy()
        t0 = time.perf_counter()
        P = VR.RolloutValuePolicy(tab, k=2, value=value, inner="best", inner_top=10, top_actions=10,
                                  trust_output=False)
        ok.append(int(U.run_trial(tab, P, l, p, trust_output=False)["success"]))
        ts.append(time.perf_counter() - t0)
    return dict(kind="large", code=code, p=p, value=value, ok=ok, seconds=sum(ts), per_trial=ts)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out, value = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    nt = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    os.makedirs(out, exist_ok=True)
    fn = lambda a: f"{out}/large_{a[0].replace(' ', '_')}_{a[1]}_{a[2]}.json"
    jobs = [(c, p, value, nt) for p in (0.1, 0.2, 0.3) for c in sorted(ST.large_codes())]
    jobs = [a for a in jobs if not os.path.exists(fn(a))]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(large, *a): a for a in jobs}
        for fu in as_completed(futs):
            a = futs[fu]
            try:
                r = fu.result()
            except Exception as e:
                print("FAILED", a, repr(e), flush=True); continue
            json.dump(r, open(fn(a), "w"))
            print(a[:3], np.mean(r["ok"]), round(r["seconds"]), "s", flush=True)
