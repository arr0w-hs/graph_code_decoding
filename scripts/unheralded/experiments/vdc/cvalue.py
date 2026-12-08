"""Value error of V_dc(S) + c * eta * (lpx - U(S)) against exact V* on the small codes.

Same state sample as calibrate.py (states the optimal policy reaches, weighted
by reach probability, and uniform states). Per state it stores V*, V_dc(S),
U(S) and lpx, from which cvalue_analyse.py forms the value for any c.
Usage: cvalue.py OUT [workers].
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NS = 1500


def job(code, p):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdcfast
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    t0 = time.perf_counter()
    _, policy, memo = U.exact_optimum(tab, p, trust_output=False, return_values=True, exact_done=True)
    # states the optimal policy reaches, with their reach probabilities
    reach = {tuple([U.UNTOUCHED] * n): 1.0}
    frontier = [tuple([U.UNTOUCHED] * n)]
    for _ in range(n):
        nxt = {}
        for st in frontier:
            a = policy.get(st)
            if a is None:
                continue
            q, Pb = a
            al = list(st); al[q] = U.MEAS[Pb]
            de = list(st); de[q] = U.DEAD
            for s2, w in ((tuple(al), 1 - p), (tuple(de), p)):
                nxt[s2] = nxt.get(s2, 0.0) + reach[st] * w
        for s2, w in nxt.items():
            reach[s2] = reach.get(s2, 0.0) + w
        frontier = list(nxt)
    states = [s for s in reach if s in policy]
    rng = np.random.default_rng(0)
    if len(states) > NS:
        w = np.array([reach[s] for s in states]); w /= w.sum()
        states = [states[i] for i in rng.choice(len(states), NS, replace=False, p=w)]
    allst = list(policy)
    uni = [allst[i] for i in rng.choice(len(allst), min(NS, len(allst)), replace=False)]
    kinds = ["reach"] * len(states) + ["uniform"] * len(uni)
    states = states + uni
    DP = vdcfast.FastDcPolicy(tab)
    rows = []
    for st, kind in zip(states, kinds):
        measured = {q: U.MEAS_BASIS[s] for q, s in enumerate(st) if s >= 2}
        dead = np.array([s == U.DEAD for s in st])
        live = tab.compatible(measured, dead)
        clear = DP._clear(measured, dead)
        r = (DP.req0 & ~clear)[live]
        v, us = DP.vdc(live, clear, p, return_parts=True)
        rows.append(dict(V=memo[st], vdc=v, US=us, lpx=U.union_lpx(r, p) if r.size else 0.0,
                         m=DP.last_m, nlive=int(live.sum()), kind=kind))
    return dict(code=code, p=p, nstates=len(policy), rows=rows, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    jobs = [(c, p) for p in (0.1, 0.2, 0.3) for c in ST.small_codes()]
    import os.path
    jobs = [j for j in jobs if not os.path.exists(f"{out}/{j[0].replace(' ', '_')}_{j[1]}.json")]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, max_tasks_per_child=1) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(f"{out}/{j[0].replace(' ', '_')}_{j[1]}.json", "w"))
            print(j, len(r["rows"]), "of", r["nstates"], "states", round(r["seconds"]), "s", flush=True)
