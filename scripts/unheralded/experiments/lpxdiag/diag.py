"""Is lpx a worse estimate of U on the large codes, or only a worse ranker?

Static g=3 pools (no replenishment), k1-cov drives the trajectory with the
study's top_actions=10 shortlist. At every decision with >1 candidate, each
child pool (alive / dead branch of each candidate) is valued by cov, lp, ie
(exact union of 12 coverage-picked sets), lpx, and a Monte Carlo estimate of
the exact pool survival U over all minimal sets (common random numbers across
the whole state, so differences between actions have little noise).
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NMC = 20000


def job(code, p, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import rollout as VR
    from gcd.unheralded import core as U
    base = ST._load_table(code, 3)
    n = base.n
    bit = (1 << np.arange(n, dtype=np.int64))
    rng = np.random.default_rng(12345)
    t0 = time.perf_counter()
    rows = []

    def mc_u(r, L):
        if r.size == 0:
            return 0.0
        m = U._minimal_sets(r)
        if (m == 0).any():
            return 1.0
        alive = np.zeros(len(L), bool)
        for chunk in np.array_split(m, max(1, len(m) // 64)):
            alive |= ((L[:, None] & chunk[None, :]) == 0).any(axis=1)
        return float(alive.mean())

    vals = {
        "cov": lambda r: U.union_coverage(r, p, 16, 128),
        "lp": lambda r: U.union_lp(r, p, 256),
        "ie": lambda r: U.union_exact(r, p, m=12, fill="coverage") if r.size else 0.0,
    }
    for l in ST._draws(code, p)[:ntrials]:
        tab = base.copy()
        drv = VR.RolloutValuePolicy(tab, k=1, value="cov", top_actions=10, trust_output=False)
        orig = drv.choose

        def choose(measured, dead_mask, live, p_, orig=orig):
            acts = drv.candidate_actions(measured, dead_mask, live)
            cand = U._shortlist(tab, acts, 10)
            if len(cand) > 1:
                L = ((rng.random((NMC, n)) < p).astype(np.int64) * bit).sum(axis=1)
                clear = drv._clear(measured, dead_mask)
                rec = {k: [] for k in ("cov", "lp", "ie", "lpx", "U")}
                child = {}
                for (q, P) in cand:
                    la, ld = drv._branches(live, q, P)
                    c1 = clear | np.int64(1 << q)
                    for tag, mask in (("a", la), ("d", ld)):
                        key = (tag, q) if tag == "d" else (tag, q, P)
                        if key in child:
                            continue
                        r = (drv.req0 & ~c1)[mask]
                        v = {k: f(r) for k, f in vals.items()}
                        v["lpx"] = max(v["lp"], v["ie"])
                        v["U"] = mc_u(r, L)
                        v["nmin"] = int(U._minimal_sets(r).size)
                        child[key] = v
                    for k in rec:
                        rec[k].append((1 - p) * child[("a", q, P)][k] + p * child[("d", q)][k])
                rows.append(dict(step=len(measured), K=len(cand),
                                 scores=rec,
                                 children=[dict(v, key=list(map(int, k[1:])) + [k[0]]) for k, v in child.items()]))
            return orig(measured, dead_mask, live, p_)
        drv.choose = choose
        U.run_trial(tab, drv, l, p, trust_output=False)
    return dict(code=code, p=p, n=n, pool=len(base), rows=rows, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    jobs = [(c, p, ntr) for p in (0.1, 0.2, 0.3) for c in sorted(ST.large_codes())]
    with ProcessPoolExecutor(3) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{out}/{j[0].replace(' ', '_')}_{j[1]}.json", "w"))
            print(j, len(r["rows"]), "decisions", round(r["seconds"]), "s", flush=True)
