"""What separates cov's choices from U's on the large codes?

Static g=3 pools, k1-cov drives the trajectory (top_actions=10). At each
decision, cov scores and Monte Carlo U scores (20000 shared samples) are
computed for every candidate; where their argmax differ, features of the two
chosen actions are recorded, each the (1-p, p) mix over the alive and lost
children, on the 64 lightest minimal routes of the child:

  conf    share of survival weight w_i = (1-p)^|R_i| on routes that conflict
          with another of these routes (shared untouched qubit, different
          Pauli or one anticommutes)
  cmass   sum_{i<j conflicting} w_i w_j / (sum w)^2
  jac     sum_{i<j} w_i w_j |R_i n R_j| / |R_i u R_j|  /  sum_{i<j} w_i w_j
  short   length of the shortest route
  nmin    number of minimal routes (all of them)
  U, cov  the values themselves
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NMC, TOPK = 20000, 64


def job(code, p, ntrials):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import rollout as VR
    from gcd.unheralded import core as U
    from gcd.unheralded.values import ccov
    pool = ST._load_table(code, 3)
    n = pool.n
    bit = (1 << np.arange(n, dtype=np.int64))
    rng = np.random.default_rng(12345)
    rows, ndec, t0 = [], 0, time.perf_counter()

    def child_feats(P, live, clear, L):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return dict(conf=0.0, cmass=0.0, jac=0.0, short=np.nan, nmin=0, U=0.0, cov=0.0)
        r = P.req0[idx] & ~clear
        w = U.popcount(r)
        m = U._minimal_sets(r)
        if (m == 0).any():
            Uv = 1.0
        else:
            alive = np.zeros(len(L), bool)
            for ch in np.array_split(m, max(1, len(m) // 64)):
                alive |= ((L[:, None] & ch[None, :]) == 0).any(axis=1)
            Uv = float(alive.mean())
        # lightest TOPK distinct minimal routes, keeping one representative each
        keep, seen = [], set()
        for j in np.argsort(w, kind="stable"):
            k = int(r[j])
            if k in seen or k not in mset:
                continue
            seen.add(k); keep.append(j)
            if len(keep) >= TOPK:
                break
        sel = idx[keep]; R = r[keep]
        pl = P.planes[:, sel] & ~clear
        sup = P.sup0[sel] & ~clear
        shared = sup[:, None] & sup[None, :]
        conflict = np.zeros(shared.shape, bool)
        for b in range(4):
            conflict |= ((pl[b][:, None] ^ pl[b][None, :]) & shared) != 0
        np.fill_diagonal(conflict, False)
        q = 1.0 - p
        wt = q ** U.popcount(R).astype(float)
        W = np.outer(wt, wt); np.fill_diagonal(W, 0.0)
        inter = U.popcount(R[:, None] & R[None, :]).astype(float)
        union = np.maximum(U.popcount(R[:, None] | R[None, :]).astype(float), 1.0)
        return dict(conf=float(wt[conflict.any(axis=1)].sum() / wt.sum()),
                    cmass=float((W * conflict).sum() / 2 / wt.sum() ** 2),
                    jac=float((W * inter / union).sum() / max(W.sum(), 1e-300)),
                    short=float(U.popcount(R).min()), nmin=int(m.size), U=Uv,
                    cov=U.union_coverage(r, p, 16, 128))

    for l in ST._draws(code, p)[:ntrials]:
        tab = pool.copy()
        drv = ccov.ConflictCovPolicy(tab, clam=1.0, top_actions=10, trust_output=False)
        orig = drv.choose

        def choose(measured, dead_mask, live, p_, orig=orig):
            nonlocal ndec, mset
            acts = drv.candidate_actions(measured, dead_mask, live)
            cand = U._shortlist(tab, acts, 10)
            if len(cand) > 1:
                ndec += 1
                L = ((rng.random((NMC, n)) < p).astype(np.int64) * bit).sum(axis=1)
                clear = drv._clear(measured, dead_mask)
                feats = {}
                for (q, P_) in cand:
                    la, ld = drv._branches(live, q, P_)
                    c1 = clear | np.int64(1 << q)
                    fa, fd = [], []
                    for msk, out in ((la, fa), (ld, fd)):
                        rr = (drv.req0 & ~c1)[msk]
                        mset = set(U._minimal_sets(rr).tolist()) if rr.size else set()
                        out.append(child_feats(drv, msk, c1, L))
                    feats[(q, P_)] = {k: (1 - p) * fa[0][k] + p * fd[0][k] for k in fa[0]}
                cs = np.array([feats[a]["cov"] for a in cand]); us = np.array([feats[a]["U"] for a in cand])
                ac, au = cand[int(np.argmax(cs))], cand[int(np.argmax(us))]
                if ac != au and us.max() - feats[ac]["U"] > 1e-3:
                    rows.append(dict(step=len(measured), cov_choice=feats[ac], u_choice=feats[au]))
            return orig(measured, dead_mask, live, p_)
        mset = set()
        drv.choose = choose
        U.run_trial(tab, drv, l, p, trust_output=False)
    return dict(code=code, p=p, decisions=ndec, rows=rows, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out, ntr = sys.argv[1], int(sys.argv[2])
    jobs = [(c, p, ntr) for p in (0.1, 0.2, 0.3) for c in sorted(ST.large_codes())]
    with ProcessPoolExecutor(3) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{out}/{j[0].replace(' ', '_')}_{j[1]}.json", "w"))
            print(j[:2], len(r["rows"]), "disagreements of", r["decisions"], round(r["seconds"]), "s", flush=True)
