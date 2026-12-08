"""Where do V_dc (D) and lpx * V_dc/U (DE) decide differently, and why?

Follows D through every loss pattern of a small code (exact, as in
evaluate.small) and asks DE for its decision at each state D reaches. At each
disagreement it records the reach probability, the exact value Q* of both
decisions (from exact_optimum), and, for both decisions, child features
averaged over the alive/lost outcomes:
  m        routes V_dc scores (its set S)
  out      live routes outside S
  outmass  lpx(all live routes) - U(S): survival credit from outside S
  vdc, U   V_dc and the exact union of S
  eff      lpx * V_dc/U; vdc and eff averaged over the children are D's and
           DE's scores of the decision, so equal scores flag ties.
Hypothesis: D undervalues breadth outside S, so DE's choices keep more outside
mass and are worth more. Usage: disagree.py OUT [workers].
"""
import itertools, json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

CELLS = [(c, p) for p in (0.1, 0.2, 0.3) for c in ("square(3,3)", "hexagonal(3,3)", "surface d=3")]


def job(code, p):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (7 << 30, 7 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdcfast
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    t0 = time.perf_counter()
    _, _, vstar = U.exact_optimum(tab, p, trust_output=False, return_values=True, exact_done=True)
    D = vdcfast.FastDcPolicy(tab, how="dc")
    DE = vdcfast.FastDcPolicy(tab, how="eff")
    seen = {}                                      # state key -> [reach, decision D, decision DE, measured, dead]

    def key(measured, dead):
        return (tuple(sorted(measured.items())), dead.tobytes())

    class Follow:
        """Plays D; records DE's decision at the same states."""
        def __init__(self, w):
            self.w = w

        def _rec(self, measured, dead, dD, dE):
            k = key(measured, dead)
            e = seen.get(k)
            if e is None:
                seen[k] = [self.w, dD, dE, dict(measured), dead.copy()]
            else:
                e[0] += self.w

        def stop(self, measured, dead, live, p):
            sD, sE = D.stop(measured, dead, live, p), DE.stop(measured, dead, live, p)
            if sD:
                aE = "STOP" if sE else DE.choose(measured, dead, live, p)
                self._rec(measured, dead, "STOP", aE)
            else:
                self._pend = (key(measured, dead), sE)
            return sD

        def choose(self, measured, dead, live, p):
            aD = D.choose(measured, dead, live, p)
            pend = getattr(self, "_pend", None)
            aE = "STOP" if (pend is not None and pend[0] == key(measured, dead) and pend[1]) \
                else DE.choose(measured, dead, live, p)
            self._pend = None
            self._rec(measured, dead, aD, aE)
            return aD

    others = [q for q in range(n) if q != n - 1]
    tot = 0.0
    for bits in itertools.product([0, 1], repeat=len(others)):
        L = np.zeros(n, bool)
        L[others] = np.array(bits, bool)
        k = sum(bits)
        w = p ** k * (1 - p) ** (len(others) - k)
        tot += w * U.run_trial(tab, Follow(w), L, p, trust_output=False)["success"]

    def status(measured, dead):
        st = [U.UNTOUCHED] * n
        for q in range(n):
            if dead[q]:
                st[q] = U.DEAD
        for q, P in measured.items():
            st[q] = U.MEAS[P]
        return st

    def stop_value(live, clear):
        done = live & ((D.need0 & ~clear) == 0)
        sets = (D.anti_b & ~clear)[done]
        if sets.size == 0:
            return 0.0
        return 1.0 if (sets == 0).any() else U.union_exact(sets, p, m=len(sets))

    def evaluate(dec, measured, dead):
        live = tab.compatible(measured, dead)
        clear = D._clear(measured, dead)
        if dec == "STOP" or dec is None:
            return dict(Q=stop_value(live, clear) if dec == "STOP" else None)
        q, P = dec
        st = status(measured, dead)
        sa, sd = list(st), list(st)
        sa[q], sd[q] = U.MEAS[P], U.DEAD
        va, vd = vstar.get(tuple(sa)), vstar.get(tuple(sd))
        Q = None if va is None or vd is None else (1 - p) * va + p * vd
        la, ld = D._branches(live, q, P)
        c1 = clear | np.int64(1 << q)
        f = dict(Q=Q, m=0.0, out=0.0, outmass=0.0, vdc=0.0, U=0.0, eff=0.0, nlive=0.0)
        for lv, wt in ((la, 1 - p), (ld, p)):
            r = (D.req0 & ~c1)[lv]
            if r.size == 0:
                continue
            v, us = D.vdc(lv, c1, p, return_parts=True)
            m = D.last_m
            lpx = U.union_lpx(r, p)
            for name, x in (("m", m), ("out", int(lv.sum()) - m), ("outmass", lpx - us),
                            ("vdc", v), ("U", us), ("eff", lpx * (min(1.0, v / us) if us > 0 else 0.0)),
                            ("nlive", int(lv.sum()))):
                f[name] += wt * x
        return f

    rows = []
    nstates = len(seen)
    for k, (w, dD, dE, measured, dead) in seen.items():
        if dD == dE:
            continue
        rows.append(dict(w=w, dD=str(dD), dE=str(dE), D=evaluate(dD, measured, dead),
                         E=evaluate(dE, measured, dead), depth=len(measured) + int(dead.sum())))
    return dict(code=code, p=p, success_D=tot, nstates=nstates, rows=rows, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fn = lambda c, p: f"{out}/{c.replace(' ', '_')}_{p}.json"
    jobs = [j for j in CELLS if not os.path.exists(fn(*j))]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, max_tasks_per_child=1) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(fn(*j), "w"))
            print(j, len(r["rows"]), "disagreements of", r["nstates"], "states", round(r["seconds"]), "s", flush=True)
