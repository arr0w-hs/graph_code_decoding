"""Lookahead on V_dc: T^k V for k = 0..K against exact V* on the small codes.

V(s) = max(stop value, V_dc with a fresh route set, V_dc on the parent's set
restricted to its live routes). The inherited set lets the parent's fallback
policy continue, which is what makes V <= TV, so V <= TV <= T^2 V <= V* are all
certified lower bounds. T uses every candidate action and the stop option.
Same state sample as calibrate.py, with the uniform states cut to NU per cell.
tlook_analyse.py checks the ordering and compares extrapolations of the
sequence with V*. Usage: tlook.py OUT [workers].
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NS = 1500
NU = 300
K = 2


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
    uni = [allst[i] for i in rng.choice(len(allst), min(NU, len(allst)), replace=False)]
    kinds = ["reach"] * len(states) + ["uniform"] * len(uni)
    states = states + uni
    DP = vdcfast.FastDcPolicy(tab)
    cache = {}

    def stop_value(live, clear):
        done = live & ((DP.need0 & ~clear) == 0)
        sets = (DP.anti_b & ~clear)[done]
        if sets.size == 0:
            return 0.0
        if (sets == 0).any():
            return 1.0
        sets = U._minimal_sets(np.unique(sets))          # same union, far fewer terms
        return U.union_exact(sets, p, m=len(sets))

    def val(measured, dead, k, inh):
        """T^k V at a state; V = max(stop, V_dc fresh, V_dc on the inherited set). Returns (value, S)."""
        key = (tuple(sorted(measured.items())), dead.tobytes(), k, inh)
        hit = cache.get(key)
        if hit is not None:
            return hit
        live = tab.compatible(measured, dead)
        if not live.any():
            cache[key] = (0.0, ())
            return cache[key]
        clear = DP._clear(measured, dead)
        best = stop_value(live, clear)
        v = DP.vdc(live, clear, p)
        S = tuple(int(i) for i in DP.last_sel)
        if v > best:
            best = v
        if inh:
            vi = DP.vdc(live, clear, p, sel=list(inh))
            if vi > best:
                best, S = vi, tuple(int(i) for i in DP.last_sel)
        if k > 0 and best < 1.0:
            for (q, P) in DP.candidate_actions(measured, dead, live):
                ma = dict(measured); ma[q] = P
                de = dead.copy(); de[q] = True
                Q = (1 - p) * val(ma, dead, k - 1, S)[0] + p * val(measured, de, k - 1, S)[0]
                if Q > best:
                    best = Q
        cache[key] = (best, S)
        return cache[key]

    rows = []
    for st, kind in zip(states, kinds):
        measured = {q: U.MEAS_BASIS[s] for q, s in enumerate(st) if s >= 2}
        dead = np.array([s == U.DEAD for s in st])
        live = tab.compatible(measured, dead)
        clear = DP._clear(measured, dead)
        vals = [val(measured, dead, k, ())[0] for k in range(K + 1)]
        rows.append(dict(V=memo[st], T=vals, stop=stop_value(live, clear), nlive=int(live.sum()),
                         nunt=sum(1 for q in range(n) if st[q] == U.UNTOUCHED and q != tab.target), kind=kind))
        if len(cache) > 400000:
            cache.clear()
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
