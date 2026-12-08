"""Step 2: the optimal policy inside the adaptive logical-fusion protocol of BPP.

Protocol (Bell, Pettersson, Paesani, PRX Quantum 4, 020328, Sec. V B; LTdecode's
AdaptiveFailureBasisFusionDecoder), for two identical graph codes A and B:

  fusion phase   pick an unused code qubit t and fuse t_A with t_B.
                   lost     1 - eta^(1/pf)          t is dead in both codes
                   success  eta^(1/pf) (1 - pf)     go to the Pauli phase with output t
                   failure  eta^(1/pf) pf           both photons measured in basis b
                 b in {X, Y, Z} is chosen by the policy (same b in both codes).
  Pauli phase    each code independently completes a route whose two logicals
                 anticommute only on t (SPC), by single-qubit Pauli measurements
                 that succeed with probability eta.

p_succ = P(XX and ZZ). The histories of the two codes agree up to the success,
afterwards the codes are independent, so the value after success at t is V_t(H)^2,
with V_t the optimal single-code completion probability from fusion history H.
Here every choice is optimal: which output to fuse next, the failure basis, and
every Pauli measurement. Exact backward induction, memoised on the live route sets.

Usage: bpp_optimal.py OUT.json [nq ...]     (graphs: bpp_graphs.SPC_SUBTHRESH)
"""
import json, os, sys, time, resource
from concurrent.futures import ProcessPoolExecutor

LOSSES = [0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.2, 0.25, 0.3]
PFAIL = 0.5
I_, X_, Z_, Y_ = 0, 1, 2, 3
MEM_GB = int(os.environ.get("MEM_GB", 3))
MAX_MEMO = int(os.environ.get("MAX_MEMO", 30_000_000))         # entries over all memos; abort the cell above this


class Target:
    """Routes for output t: (x, z) logical pairs anticommuting only on t."""

    def __init__(self, tab_full, t, n):
        import numpy as np
        sel = np.flatnonzero(tab_full.anti.sum(axis=1) == 1)
        basis = tab_full.basis[sel]
        K = len(sel)
        self.t, self.K = t, K
        self.all = (1 << K) - 1
        self.keep = [[0] * 4 for _ in range(n)]     # routes compatible with P measured at q
        self.notouch = [0] * n                      # routes not acting on q
        self.notneed = [0] * n                      # routes needing nothing at q
        for k in range(K):
            b = 1 << k
            for q in range(n):
                P = int(basis[k, q]) if q != t else 0
                if P == 0:
                    self.notneed[q] |= b
                    if q != t:
                        self.notouch[q] |= b
                    for Q in (X_, Z_, Y_):
                        self.keep[q][Q] |= b
                else:
                    self.keep[q][P] |= b
        self.n = n


def solve(T, n, eta, pfail=PFAIL):
    import numpy as np
    import unheralded as U
    eps = 1 - eta
    pf_ok = eta ** (1 / pfail)
    p_s, p_f, p_l = pf_ok * (1 - pfail), pf_ok * pfail, 1 - pf_ok
    tg = [Target(U.OperatorTable.enumerate_all(T, 3, target_qubit=t), t, n) for t in range(n)]
    memo2 = [dict() for _ in range(n)]
    memo1 = {}
    count = [0]

    def needed(tt, live):
        m = 0
        for q in range(n):
            if q != tt.t and live & ~tt.notneed[q]:
                m |= 1 << q
        return m

    def V(tt, live, done):
        """Optimal single-code completion probability (output fused, alive)."""
        if live == 0:
            return 0.0
        need = needed(tt, live)
        done &= need
        if need & ~done == 0:
            return 1.0
        key = (live, done)
        m = memo2[tt.t]
        hit = m.get(key)
        if hit is not None:
            return hit
        # finished if some live route needs nothing outside `done`
        fin = live
        for q in range(n):
            if (need >> q) & 1 and not (done >> q) & 1:
                fin &= tt.notneed[q]
        if fin:
            m[key] = 1.0
            return 1.0
        best = 0.0
        for q in range(n):
            if not (need >> q) & 1 or (done >> q) & 1:
                continue
            nd = live & ~tt.notneed[q]
            dead = live & tt.notouch[q]
            vd = None
            for P in (X_, Z_, Y_):
                if nd & tt.keep[q][P] == 0:
                    continue
                if vd is None:
                    vd = V(tt, dead, done)
                v = eta * V(tt, live & tt.keep[q][P], done | (1 << q)) + eps * vd
                if v > best:
                    best = v
            if best >= 1.0:
                break
        m[key] = best
        count[0] += 1
        if count[0] > MAX_MEMO:
            raise MemoryError("memo cap")
        return best

    def W(used, lives, done):
        """Fusion phase. used: bitmask of attempted outputs; lives[t]: live routes of t."""
        key = (used, done, lives)
        hit = memo1.get(key)
        if hit is not None:
            return hit
        best = 0.0
        for t in range(n):
            if (used >> t) & 1 or lives[t] == 0:
                continue
            tt = tg[t]
            vs = V(tt, lives[t], done)
            if vs == 0.0:
                continue
            u2 = used | (1 << t)
            # lost: t dead in both codes
            ll = tuple(0 if (u2 >> s) & 1 else lives[s] & tg[s].notouch[t] for s in range(n))
            base = p_s * vs * vs + p_l * W(u2, ll, done)
            # failure: best basis for the remaining outputs
            vf = 0.0
            for P in (X_, Z_, Y_):
                lf = tuple(0 if (u2 >> s) & 1 else lives[s] & tg[s].keep[t][P] for s in range(n))
                v = W(u2, lf, done | (1 << t))
                if v > vf:
                    vf = v
            v = base + p_f * vf
            if v > best:
                best = v
        memo1[key] = best
        count[0] += 1
        if count[0] > MAX_MEMO:
            raise MemoryError("memo cap")
        return best

    sys.setrecursionlimit(10000)
    lives0 = tuple(tt.all for tt in tg)
    val = W(0, lives0, 0)
    single = [V(tt, tt.all, 0) for tt in tg]
    return val, dict(states=count[0], routes=[tt.K for tt in tg], single=single)


def job(nq, loss):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (MEM_GB << 30, MEM_GB << 30))
    import numpy as np, networkx as nx
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bpp_graphs as BG
    import stabiliser_code as sc, tableau as ta
    g = BG.graph(nq)
    adj = nx.to_numpy_array(g, nodelist=range(nq), dtype=np.uint16)
    _, _, T = sc.create_graph_code(adj, code_node=0)
    T = np.asarray(ta.to_gf2_tableau(T), dtype=np.uint8)
    n = T.shape[1] // 2
    t0 = time.perf_counter()
    try:
        v, info = solve(T, n, 1 - loss)
    except MemoryError as e:
        return dict(nq=nq, loss=loss, error=repr(e), seconds=time.perf_counter() - t0)
    return dict(nq=nq, loss=loss, p_succ=v, seconds=time.perf_counter() - t0, **info)


if __name__ == "__main__":
    fn = sys.argv[1]
    nqs = list(map(int, sys.argv[2:])) or list(range(5, 12))
    res = json.load(open(fn)) if os.path.exists(fn) else []
    have = {(r["nq"], r["loss"]) for r in res if "p_succ" in r}
    cells = [(nq, l) for nq in nqs for l in LOSSES if (nq, l) not in have]
    workers = int(os.environ.get("WORKERS", 3))
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(job, *c) for c in cells]
        for c, f in zip(cells, futs):
            try:
                r = f.result()
            except Exception as e:
                r = dict(nq=c[0], loss=c[1], error=repr(e))
            res = [x for x in res if (x["nq"], x["loss"]) != c] + [r]
            json.dump(sorted(res, key=lambda x: (x["nq"], x["loss"])), open(fn, "w"), indent=1)
            print(c, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()
                      if k in ("p_succ", "seconds", "states", "error")}, flush=True)
