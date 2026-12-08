"""k1-cov vs k1-lpx vs k1 with Monte Carlo exact U, on static g=3 pools.

Same draws as the large study (first `ntrials`), no replenishment, so the
difference to the study isolates the pool refresh. trust_output=False, the
study's top_actions=10 shortlist.
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NMC = 10000


def job(code, p, label, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import rollout as VR
    from gcd.unheralded import core as U
    base = ST._load_table(code, 3)
    n = base.n
    bit = (1 << np.arange(n, dtype=np.int64))
    L = ((np.random.default_rng(777).random((NMC, n)) < p).astype(np.int64) * bit).sum(axis=1)

    def mc_u(r, p_):
        if r.size == 0:
            return 0.0
        m = U._minimal_sets(r)
        if (m == 0).any():
            return 1.0
        alive = np.zeros(len(L), bool)
        for chunk in np.array_split(m, max(1, len(m) // 64)):
            alive |= ((L[:, None] & chunk[None, :]) == 0).any(axis=1)
        return float(alive.mean())

    ok, t0 = [], time.perf_counter()
    for l in ST._draws(code, p)[:ntrials]:
        tab = base.copy()
        pol = VR.RolloutValuePolicy(tab, k=1, value="cov" if label == "U" else label,
                                    top_actions=10, trust_output=False)
        if label == "U":
            pol._value = mc_u
        ok.append(int(U.run_trial(tab, pol, l, p, trust_output=False)["success"]))
    return dict(code=code, p=p, label=label, ok=ok, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out, ntr = sys.argv[1], int(sys.argv[2])
    jobs = [(c, p, lab, ntr) for lab in ("cov", "lpx", "U") for p in (0.1, 0.2, 0.3)
            for c in sorted(ST.large_codes())]
    with ProcessPoolExecutor(3) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{out}/{j[0].replace(' ', '_')}_{j[1]}_{j[2]}.json", "w"))
            print(j[:3], np.mean(r["ok"]).round(3), round(r["seconds"]), "s", flush=True)
