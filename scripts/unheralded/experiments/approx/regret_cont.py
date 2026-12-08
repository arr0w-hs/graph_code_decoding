"""Lower bound vs approximations of V*: regret of the greedy action on the small codes.

States: those the optimal policy reaches (weighted by reach probability, at most NS
per cell). At each, every measurement action a is scored by
    score_f(a) = (1-p) f_k(alive child) + p f_k(lost child)
and regret = V*(s) - Q*(s, a_hat), averaged over tied top actions.
f_1 = max(stop, base value); f_2 = one exact Bellman step on f_1 over all actions
(for the bound V_dc also max'ed with f_1, its certified fallback form).
Base values from (stop, V_dc, U(S), lpx) at each node:
  vdc    V_dc                        certified lower bound
  lpx    lpx of the live routes      estimate of U (upper side)
  eff    lpx * V_dc/U(S)             earlier approximation
  shrink V_dc + 0.5 eta (lpx - U(S)) earlier approximation, c = 0.5
  mid    (V_dc + lpx)/2              interpolation, lambda = 0.5
  cont   V_dc with continuation c*eta*Uhat(outside routes), c = 1   (vdccont.py)
  cont5  same with c = 0.5
Usage: regret_cont.py OUT [workers]
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NS = 400
NAMES = ("vdc", "lpx", "eff", "shrink", "mid", "cont", "cont5")
CODES = ("crazy(2,3)", "crazy(2,4)", "surface d=3", "crazy(3,3)", "square(3,3)", "hexagonal(3,3)")
CELLS = [(c, p) for c in CODES for p in (0.1, 0.2, 0.3)]


def combine(b):
    stop, v, us, lpx, c1, c5 = b
    eta = min(1.0, v / us) if us > 0 else 0.0
    raw = dict(vdc=v, lpx=lpx, eff=lpx * eta, shrink=v + 0.5 * eta * max(lpx - us, 0.0), mid=0.5 * (v + lpx),
               cont=c1, cont5=c5)
    return {k: max(stop, x) for k, x in raw.items()}


def job(code, p):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdccont
    T = ST.small_codes()[code]
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    t0 = time.perf_counter()
    _, policy, vstar = U.exact_optimum(tab, p, trust_output=False, return_values=True, exact_done=True)
    reach, frontier = {tuple([U.UNTOUCHED] * n): 1.0}, [tuple([U.UNTOUCHED] * n)]
    for _ in range(n):
        nxt = {}
        for st in frontier:
            a = policy.get(st)
            if a is None:
                continue
            q, P = a
            al, de = list(st), list(st)
            al[q], de[q] = U.MEAS[P], U.DEAD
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
    D = vdccont.ContDcPolicy(tab)
    base_cache, f2_cache = {}, {}

    def stop_value(live, clear):
        done = live & ((D.need0 & ~clear) == 0)
        sets = (D.anti_b & ~clear)[done]
        if sets.size == 0:
            return 0.0
        if (sets == 0).any():
            return 1.0
        sets = np.unique(sets)
        return U.union_exact(sets, p, m=len(sets))

    def f1(live, clear):
        k = (live.tobytes(), int(clear))
        hit = base_cache.get(k)
        if hit is None:
            r = (D.req0 & ~clear)[live]
            if r.size == 0:
                hit = {nm: 0.0 for nm in NAMES}
            else:
                v, us, (c1, c5) = D.vdc_parts(live, clear, p, cs=(1.0, 0.5))
                hit = combine((stop_value(live, clear), v, us, U.union_lpx(r, p), c1, c5))
            base_cache[k] = hit
        return hit

    def actions(live, clear):
        need = (D.need0 & ~clear)[live]
        u = int(np.bitwise_or.reduce(need)) if need.size else 0
        out = []
        for q in range(n):
            if u >> q & 1:
                sel = live & ((D.need0 >> np.int64(q)) & 1 != 0) & ((clear >> np.int64(q)) & 1 == 0)
                for P in np.unique(tab.basis[sel, q]):
                    if P:
                        out.append((q, int(P)))
        return out

    def f2(live, clear):
        k = (live.tobytes(), int(clear))
        hit = f2_cache.get(k)
        if hit is None:
            b = f1(live, clear)
            acts = actions(live, clear) if live.any() else []
            if not acts:                              # nothing left to measure: T f = f
                f2_cache[k] = b
                return b
            # pure Bellman step from the stop option; the bound keeps its fallback (max with f1)
            s0 = stop_value(live, clear)
            hit = {nm: (b[nm] if nm == "vdc" else s0) for nm in NAMES}
            for q, P in acts:
                la, ld = D._branches(live, q, P)
                c2 = clear | np.int64(1 << q)
                A, B = f1(la, c2), f1(ld, c2)
                for nm in NAMES:
                    s = (1 - p) * A[nm] + p * B[nm]
                    if s > hit[nm]:
                        hit[nm] = s
            f2_cache[k] = hit
        return hit

    tot = {f"{nm}{k}": 0.0 for nm in NAMES for k in (1, 2)}
    tot["wsum"] = 0.0
    nact = 0
    for st in states:
        measured = {q: U.MEAS_BASIS[x] for q, x in enumerate(st) if x >= 2}
        dead = np.array([x == U.DEAD for x in st])
        live, clear = tab.compatible(measured, dead), D._clear(measured, dead)
        acts, qstar, sc = [], [], {f"{nm}{k}": [] for nm in NAMES for k in (1, 2)}
        for q, P in actions(live, clear):
            sa, sd = list(st), list(st)
            sa[q], sd[q] = U.MEAS[P], U.DEAD
            va, vd = vstar.get(tuple(sa)), vstar.get(tuple(sd))
            if va is None or vd is None:
                continue
            qstar.append((1 - p) * va + p * vd)
            la, ld = D._branches(live, q, P)
            c2 = clear | np.int64(1 << q)
            for k, f in ((1, f1), (2, f2)):
                A, B = f(la, c2), f(ld, c2)
                for nm in NAMES:
                    sc[f"{nm}{k}"].append((1 - p) * A[nm] + p * B[nm])
        if not qstar:
            continue
        nact += len(qstar)
        qstar = np.array(qstar)
        w = reach[st]
        tot["wsum"] += w
        for key, s in sc.items():
            s = np.array(s)
            top = s >= s.max() - 1e-12
            tot[key] += w * (vstar[st] - qstar[top].mean())
    return dict(code=code, p=p, states=len(states), actions=nact, regret=tot, seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fn = lambda c, p: f"{out}/{c.replace(' ', '_')}_{p}.json"
    jobs = [j for j in CELLS if not os.path.exists(fn(*j))]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6, max_tasks_per_child=1) as ex:
        futs = [(j, ex.submit(job, *j)) for j in jobs]
        for j, f in futs:
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(fn(*j), "w"))
            print(j, r["states"], "states", round(r["seconds"]), "s", flush=True)
