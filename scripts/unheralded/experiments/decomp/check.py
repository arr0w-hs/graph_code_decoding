"""How much does a decomposable route family lose against the general pool?

Base route r0 = (X0, Z0). A variant changes r0 only on a region D (no new or
moved anticommuting qubits, D disjoint from them). Variants with disjoint
regions combine freely: r0 with each patch replaced by any one of its variants
is again a g-SPF pair with the same anticommuting set. With disjoint patches
P_1..P_k, losses and basis choices in different patches are independent, so the
best policy on that family has

    V_A = (1-p)^{|frame| + |anti minus target|} * prod_i V*_i,

frame = r0's measured qubits outside every patch, V*_i the exact optimum of
patch i alone. V_A is the success probability of an explicit policy, so V_A <= V*.
Variants come from the pool and from r0 times low-weight stabilisers; patches
are single variant regions or unions of two overlapping ones (at most PCAP
qubits), packed disjointly by greedy gain over leaving their qubits in the frame.
Usage: check.py OUT [workers]
"""
import json, os, sys, resource, time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

PS = (0.1, 0.2, 0.3)
NBASE, NVAR, PCAP, CCAP, DMAX, SWMAX = 12, 120, 10, 16, 8, 8
S = "/tmp/claude-1001/-home-ake-Documents-Graph-states-spf/1c3dfdba-366f-433c-b649-b3b27627851a/scratchpad"


@lru_cache(maxsize=200000)
def patch_value(used, basis, p):
    """Exact optimum on one patch. used[c]: bitmask of local qubits config c measures;
    basis[c][q]: its Pauli there. Success iff some config has all its qubits measured alive."""
    nc = len(used)
    full = (1 << nc) - 1

    @lru_cache(maxsize=None)
    def V(live, malive):
        best = 0.0
        need = 0
        for c in range(nc):
            if live >> c & 1:
                if used[c] & ~malive == 0:
                    return 1.0
                need |= used[c]
        need &= ~malive
        q = 0
        while need >> q:
            if need >> q & 1:
                Bs = {basis[c][q] for c in range(nc) if live >> c & 1 and used[c] >> q & 1}
                users = sum(1 << c for c in range(nc) if used[c] >> q & 1)
                dead = V(live & ~users, malive)
                for P in Bs:
                    kill = sum(1 << c for c in range(nc) if used[c] >> q & 1 and basis[c][q] != P)
                    v = (1 - p) * V(live & ~kill, malive | 1 << q) + p * dead
                    best = max(best, v)
            q += 1
        return best

    return V(full, 0)


def low_weight_stabs(T, n):
    T = np.asarray(T, np.uint8) % 2
    rows = [r for r in T]
    w = lambda v: int(((v[:n] | v[n:]) != 0).sum())
    out = {r.tobytes(): r for r in rows if w(r) <= SWMAX}
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            s = rows[i] ^ rows[j]
            if w(s) <= SWMAX:
                out.setdefault(s.tobytes(), s)
    return np.array(list(out.values()), np.uint8)


def decompose(tab, stabs, i, target):
    """Best-effort decomposition around route i. Returns (base qubits, anti count, candidate regions with their configs)."""
    from gcd.unheralded import core as U
    n = tab.n
    x0, z0 = tab.xs[i], tab.zs[i]
    anti0 = tab.anti[i].copy()
    xs = [tab.xs, x0 ^ stabs, np.repeat(x0[None], len(stabs), 0), x0 ^ stabs]
    zs = [tab.zs, np.repeat(z0[None], len(stabs), 0), z0 ^ stabs, z0 ^ stabs]
    V = U.OperatorTable(np.vstack(xs), np.vstack(zs), n, tab.g, target)
    dx, dz = V.xs ^ x0, V.zs ^ z0
    D = (dx[:, :n] | dx[:, n:] | dz[:, :n] | dz[:, n:]).astype(bool)
    ok = (V.anti == anti0).all(1) & ~(D & anti0).any(1) & D.any(1) & (D.sum(1) <= DMAX)
    idx = np.flatnonzero(ok)
    # dedupe by (D, pattern on D)
    seen, vs = set(), []
    for k in idx[np.argsort(D[idx].sum(1), kind="stable")]:
        key = (D[k].tobytes(), (V.basis[k] * D[k]).tobytes(), (V.supp[k] & D[k]).tobytes())
        if key not in seen:
            seen.add(key); vs.append(k)
    base_used = tab.supp[i] & ~anti0
    if target is not None:
        base_used[target] = False
    vs = vs[:NVAR]
    nanti = int(anti0.sum()) - (1 if target is not None and anti0[target] else 0)
    cfgs = [(base_used, tab.basis[i])] + [(V.supp[k] & ~V.anti[k], V.basis[k]) for k in vs]
    Dv = [D[k] for k in vs]
    # candidate regions: single variant regions and unions of two overlapping ones
    regions = {}
    for a_, da in enumerate(Dv):
        regions.setdefault(da.tobytes(), da)
        for db in Dv[a_ + 1:]:
            if (da & db).any():
                u = da | db
                if u.sum() <= PCAP:
                    regions.setdefault(u.tobytes(), u)
    regs = []
    for m in regions.values():
        qs = np.flatnonzero(m)
        inside = [j for j, d in enumerate(Dv) if not (d & ~m).any()][:CCAP - 1]
        loc = {q: t for t, q in enumerate(qs)}
        cs = set()
        for sup, bas in [cfgs[0]] + [cfgs[j + 1] for j in inside]:
            cs.add((sum(1 << loc[q] for q in qs if sup[q]), tuple(int(bas[q]) for q in qs)))
        cs = sorted(cs)
        regs.append((m, tuple(c[0] for c in cs), tuple(c[1] for c in cs), int((m & base_used).sum())))
    return base_used, nanti, regs


def assemble(base_used, nanti, regs, p):
    """Greedy disjoint packing by gain V*_patch / (1-p)^(base qubits in patch)."""
    scored = []
    for m, used, basis, nb in regs:
        v = patch_value(used, basis, p)
        g = v / (1 - p) ** nb
        if g > 1 + 1e-12:
            scored.append((g, v, m, len(used)))
    scored.sort(key=lambda t: -t[0])
    taken = np.zeros(len(base_used), bool)
    val, shape = 1.0, []
    for g, v, m, nc in scored:
        if (m & taken).any():
            continue
        taken |= m
        val *= v
        shape.append((nc, int(m.sum())))
    frame = int((base_used & ~taken).sum())
    return val * (1 - p) ** (frame + nanti), frame, shape


def job(kind, code):
    os.nice(15)
    cap = min(4 << 30, resource.getrlimit(resource.RLIMIT_AS)[1] % (1 << 62) or 4 << 30)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdcfast
    t0 = time.perf_counter()
    if kind == "small":
        T = ST.small_codes()[code]
        n = T.shape[1] // 2
        tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
        target = n - 1
    else:
        T = ST.large_codes()[code]
        n = T.shape[1] // 2
        tab = ST._load_table(code, 3)
        target = None
    import stabiliser_code as sc
    T2 = np.asarray(sc.initialise_logical_basis(T, logical_qubit=0)[0], np.uint8)
    stabs = low_weight_stabs(T2, n)
    order = np.argsort(tab.weights, kind="stable")[:NBASE]
    res = dict(kind=kind, code=code, n=n, routes=len(tab), stabs=len(stabs), best={})
    decs = [(int(i),) + decompose(tab, stabs, int(i), target) for i in order]
    P = vdcfast.FastDcPolicy(tab, cmax=10, trust_output=False)
    live = np.ones(len(tab), bool)
    for p in PS:
        rows = []
        for i, base_used, nanti, regs in decs:
            v, frame, shape = assemble(base_used, nanti, regs, p)
            rows.append((v, i, frame, nanti, shape))
        v, i, frame, nanti, shape = max(rows, key=lambda t: t[0])
        r = dict(VA=v, base=i, base_weight=int(tab.weights[i]), frame=frame, anti=nanti, patches=shape,
                 Vdc=P.vdc(live, np.int64(0), p), lpx=U.union_lpx(P.req0, p))
        if kind == "small" and n <= 9:
            r["Vstar"] = U.exact_optimum(tab, p, trust_output=False, exact_done=True)[0]
        if kind == "large":
            f = f"{S}/lpxdiag/pol/{code.replace(' ', '_')}_{p}_cov.json"
            if os.path.exists(f):
                d = json.load(open(f))
                ok = d.get("ok") or d.get("success")
                r["cov_policy"] = float(np.mean(ok)) if isinstance(ok, list) else ok
        res["best"][str(p)] = r
    res["seconds"] = time.perf_counter() - t0
    return res


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    out = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    os.makedirs(out, exist_ok=True)
    jobs = [("small", c) for c in ST.small_codes()] + [("large", c) for c in sorted(ST.large_codes())]
    fn = lambda k, c: f"{out}/{k}_{c.replace(' ', '_')}.json"
    jobs = [j for j in jobs if not os.path.exists(fn(*j))]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
            except Exception as e:
                print("FAILED", j, repr(e), flush=True); continue
            json.dump(r, open(fn(*j), "w"))
            b = r["best"]["0.2"]
            print(j[1], f"p=0.2 VA={b['VA']:.4f} Vdc={b['Vdc']:.4f} lpx={b['lpx']:.4f}", b.get("Vstar", ""), b.get("cov_policy", ""),
                  f"frame={b['frame']} anti={b['anti']} patches={b['patches']} {r['seconds']:.0f}s", flush=True)
