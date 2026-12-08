"""Optimal adaptive logical fusion when Pauli measurements may precede the fusion.

Relaxes BPP's fuse-first order. Before a fusion has succeeded the policy may
  * measure an untouched qubit q of code A or of code B in a Pauli basis P
    (survives w.p. eta; afterwards q can no longer be an output), or
  * fuse an untouched pair (t_A, t_B): success / failure (both photons measured
    in the chosen basis b) / loss, as in bpp_optimal.py.
After a success at t the codes finish independently: value V_t(A) * V_t(B),
with V_t the optimal single-code completion (bpp_optimal's Pauli phase).
Everything else (routes anticommuting only on the output, pf, loss model) as in
bpp_optimal.py, so with Pauli actions disabled this reproduces its optimum.

The root report says whether an early Pauli measurement is ever strictly better
than fusing, and the optimal policy is traversed exactly to collect how many
single-qubit measurements it makes before the successful fusion.
Usage: interleaved.py OUT.json nq [nq ...]
"""
import json, os, sys, time, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpp_optimal import Target, PFAIL, X_, Z_, Y_

LOSSES = [0.01, 0.05, 0.1, 0.2, 0.3]
MEM_GB = int(os.environ.get("MEM_GB", 4))
MAX_MEMO = int(os.environ.get("MAX_MEMO", 20_000_000))
NAME = {X_: "X", Z_: "Z", Y_: "Y"}


class Solver:
    def __init__(self, T, n, loss, allow_pauli=True):
        import unheralded as U
        self.n, self.eps, self.eta = n, loss, 1 - loss
        ok = self.eta ** (1 / PFAIL)
        self.p_s, self.p_f, self.p_l = ok * (1 - PFAIL), ok * PFAIL, 1 - ok
        self.tg = [Target(U.OperatorTable.enumerate_all(T, 3, target_qubit=t), t, n) for t in range(n)]
        self.allow_pauli = allow_pauli
        self.m2 = [dict() for _ in range(n)]
        self.m1 = {}
        self.count = 0

    # ---- single code, output fused: optimal completion ----------------------
    def needed(self, tt, live):
        m = 0
        for q in range(self.n):
            if q != tt.t and live & ~tt.notneed[q]:
                m |= 1 << q
        return m

    def V(self, t, live, done):
        if live == 0:
            return 0.0
        tt = self.tg[t]
        need = self.needed(tt, live)
        done &= need
        if need & ~done == 0:
            return 1.0
        key = (live, done)
        m = self.m2[t]
        hit = m.get(key)
        if hit is not None:
            return hit
        best = 0.0
        for q in range(self.n):
            if not (need >> q) & 1 or (done >> q) & 1:
                continue
            nd = live & ~tt.notneed[q]
            vd = None
            for P in (X_, Z_, Y_):
                if nd & tt.keep[q][P] == 0:
                    continue
                if vd is None:
                    vd = self.V(t, live & tt.notouch[q], done)
                v = self.eta * self.V(t, live & tt.keep[q][P], done | (1 << q)) + self.eps * vd
                if v > best:
                    best = v
            if best >= 1.0:
                break
        m[key] = best
        self._tick()
        return best

    def _tick(self):
        self.count += 1
        if self.count > MAX_MEMO:
            raise MemoryError("memo cap")

    # ---- code states: (lives tuple per output, done mask, gone mask) --------
    def c_meas(self, c, q, P):
        lives, done, gone = c
        lv = tuple(0 if s == q else lives[s] & self.tg[s].keep[q][P] for s in range(self.n))
        return lv, done | (1 << q), gone | (1 << q)

    def c_dead(self, c, q):
        lives, done, gone = c
        lv = tuple(0 if s == q else lives[s] & self.tg[s].notouch[q] for s in range(self.n))
        return lv, done, gone | (1 << q)

    def pauli_actions(self, c):
        """(q, P) on untouched q that some live route of another output needs."""
        lives, done, gone = c
        out = []
        for q in range(self.n):
            if (gone >> q) & 1:
                continue
            for P in (X_, Z_, Y_):
                if any(s != q and lives[s] & ~self.tg[s].notneed[q] & self.tg[s].keep[q][P]
                       for s in range(self.n)):
                    out.append((q, P))
        return out

    def actions(self, A, B):
        """All actions with their branch list [(prob, A', B') or (prob, value)]."""
        acts = []
        gA, gB = A[2], B[2]
        for t in range(self.n):
            if (gA >> t) & 1 or (gB >> t) & 1 or A[0][t] == 0 or B[0][t] == 0:
                continue
            vs = self.V(t, A[0][t], A[1]) * self.V(t, B[0][t], B[1])
            lost = (self.c_dead(A, t), self.c_dead(B, t))
            for P in (X_, Z_, Y_):
                acts.append((("fuse", t, P), [(self.p_s, vs), (self.p_l, lost),
                                              (self.p_f, (self.c_meas(A, t, P), self.c_meas(B, t, P)))]))
        if self.allow_pauli:
            for side, C, O in (("A", A, B), ("B", B, A)):
                if side == "B" and A == B:
                    break                                   # symmetric: A covers it
                for q, P in self.pauli_actions(C):
                    al, de = self.c_meas(C, q, P), self.c_dead(C, q)
                    br = [(self.eta, (al, O)), (self.eps, (de, O))] if side == "A" else \
                         [(self.eta, (O, al)), (self.eps, (O, de))]
                    acts.append((("pauli", side, q, P), br))
        return acts

    def W(self, A, B):
        key = (A, B) if A <= B else (B, A)
        hit = self.m1.get(key)
        if hit is not None:
            return hit
        best = 0.0
        for a, br in self.actions(A, B):
            v = 0.0
            for pr, x in br:
                v += pr * (x if isinstance(x, float) else self.W(*x))
            if v > best + 1e-15:
                best = v
        self.m1[key] = best
        self._tick()
        return best

    def q_values(self, A, B):
        out = []
        for a, br in self.actions(A, B):
            v = sum(pr * (x if isinstance(x, float) else self.W(*x)) for pr, x in br)
            out.append((v, a))
        return out

    def root(self):
        lives = tuple(tt.all for tt in self.tg)
        c = (lives, 0, 0)
        return c, c

    # ---- traverse the optimal policy (ties broken towards fusing) -----------
    def traverse(self, tol=1e-12):
        stats = dict(pauli_before_success={}, first_action={}, pauli_before_first_fusion={})
        hist = []

        def best_action(A, B):
            qv = self.q_values(A, B)
            if not qv:
                return None, 0.0, 0.0
            vmax = max(v for v, _ in qv)
            fus = [(v, a) for v, a in qv if a[0] == "fuse"]
            fmax = max((v for v, _ in fus), default=-1.0)
            pmax = max((v for v, a in qv if a[0] == "pauli"), default=-1.0)
            if pmax >= vmax - tol:
                stats["pauli_tie_weight"] = stats.get("pauli_tie_weight", 0.0) + cur[0]
            stats["min_pauli_margin"] = min(stats.get("min_pauli_margin", 1.0),
                                            max(fmax, vmax) - pmax if pmax >= 0 else 1.0)
            if fmax >= vmax - tol:                          # fusing is (co-)optimal
                return max(fus)[1], vmax, fmax
            return max(qv)[1], vmax, fmax

        def add(d, k, w):
            d[k] = d.get(k, 0.0) + w

        cur = [1.0]

        def go(A, B, w, npauli, fused_yet, depth):
            cur[0] = w
            a, vmax, fmax = best_action(A, B)
            if a is None or w < 1e-14:
                return
            if depth == 0:
                stats["root_best"], stats["root_best_fusion"] = vmax, fmax
                stats["root_best_pauli"] = max((v for v, b in self.q_values(A, B) if b[0] == "pauli"), default=-1.0)
                stats["first_action"] = str(a)
            if a[0] == "fuse":
                if not fused_yet:
                    add(stats["pauli_before_first_fusion"], npauli, w)
                t, P = a[1], a[2]
                add(stats["pauli_before_success"], npauli, w * self.p_s)
                go(*self.c_dead_pair(A, B, t), w * self.p_l, npauli, True, depth + 1)
                go(self.c_meas(A, t, P), self.c_meas(B, t, P), w * self.p_f, npauli, True, depth + 1)
            else:
                _, side, q, P = a
                C = A if side == "A" else B
                al, de = self.c_meas(C, q, P), self.c_dead(C, q)
                if side == "A":
                    go(al, B, w * self.eta, npauli + 1, fused_yet, depth + 1)
                    go(de, B, w * self.eps, npauli + 1, fused_yet, depth + 1)
                else:
                    go(A, al, w * self.eta, npauli + 1, fused_yet, depth + 1)
                    go(A, de, w * self.eps, npauli + 1, fused_yet, depth + 1)

        go(*self.root(), 1.0, 0, False, 0)
        return stats

    def c_dead_pair(self, A, B, t):
        return self.c_dead(A, t), self.c_dead(B, t)


def job(nq, loss):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (MEM_GB << 30, MEM_GB << 30))
    import numpy as np, networkx as nx
    import bpp_graphs as BG, stabiliser_code as sc, tableau as ta
    sys.setrecursionlimit(20000)
    g = BG.graph(nq)
    adj = nx.to_numpy_array(g, nodelist=range(nq), dtype=np.uint16)
    T = np.asarray(ta.to_gf2_tableau(sc.create_graph_code(adj, code_node=0)[2]), dtype=np.uint8)
    n = T.shape[1] // 2
    out = dict(nq=nq, loss=loss)
    for allow in (False, True):
        t0 = time.perf_counter()
        S = Solver(T, n, loss, allow_pauli=allow)
        try:
            v = S.W(*S.root())
            r = dict(p_succ=v, states=S.count, seconds=time.perf_counter() - t0)
            if allow:
                r.update(S.traverse())
            out["interleaved" if allow else "fuse_first"] = r
        except MemoryError as e:
            out["interleaved" if allow else "fuse_first"] = dict(error=repr(e))
    return out


if __name__ == "__main__":
    fn = sys.argv[1]
    res = json.load(open(fn)) if os.path.exists(fn) else []
    have = {(r["nq"], r["loss"]) for r in res}
    for nq in map(int, sys.argv[2:]):
        for l in LOSSES:
            if (nq, l) in have:
                continue
            r = job(nq, l)
            res.append(r)
            json.dump(res, open(fn, "w"), indent=1)
            ff, il = r["fuse_first"], r["interleaved"]
            print(nq, l, "fuse-first", round(ff.get("p_succ", -1), 6), "interleaved", round(il.get("p_succ", -1), 6),
                  il.get("first_action"), "root pauli", round(il.get("root_best_pauli", -1), 6),
                  "ties", il.get("pauli_tie_weight", 0.0), "min margin", il.get("min_pauli_margin"), il.get("states"), round(il.get("seconds", 0), 1),
                  il.get("error", ""), flush=True)
