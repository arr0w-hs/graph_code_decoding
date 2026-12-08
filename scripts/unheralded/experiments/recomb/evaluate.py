"""k1-cov and k1-lpx on fixed pools augmented by recombination, large codes, 200 draws."""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def large(code, p, value, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import rollout as VR
    from gcd.unheralded import core as U
    from gcd.unheralded.values import recomb
    tab0 = ST._load_table(code, 3)
    xs, zs, a, b, _ = recomb.recombine(tab0, 3)
    aug = U.OperatorTable(np.vstack([tab0.xs, xs[a]]), np.vstack([tab0.zs, zs[b]]), tab0.n, 3, None)
    ok, t0 = [], time.perf_counter()
    for l in ST._draws(code, p)[:ntrials]:
        tab = aug.copy()
        P = VR.RolloutValuePolicy(tab, k=1, value=value, top_actions=10, trust_output=False)
        ok.append(int(U.run_trial(tab, P, l, p, trust_output=False)["success"]))
    return dict(code=code, p=p, value=value, pool=len(aug), ok=ok, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    jobs = [(c, p, v, 200) for v in ("cov", "lpx") for p in (0.1, 0.2, 0.3) for c in sorted(ST.large_codes())]
    with ProcessPoolExecutor(3, max_tasks_per_child=1) as ex:
        futs = [(j, ex.submit(large, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{out}/{j[0].replace(' ', '_')}_{j[1]}_{j[2]}.json", "w"))
            print(j[:3], np.mean(r["ok"]), round(r["seconds"]), "s", flush=True)
