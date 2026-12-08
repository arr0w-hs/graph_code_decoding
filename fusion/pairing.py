"""Optimal adaptive logical fusion when any pair (t_A, s_B) may be fused.

BPP fuse t_A with t_B. Here the policy may fuse an untouched t in code A with
any untouched s in code B (failure: both photons measured along the same axis b,
which is what a fusion with success = {XX, ZZ} allows; loss: t dead in A, s dead
in B). After success the value is V_t(A) * V_s(B). Fuse-first, no interleaving.
Compares with the matched optimum (s = t only) and reports how much probability
the optimal policy puts on unmatched fusions, and their graph distance.
Usage: pairing.py OUT.json nq [nq ...]
"""
import json, os, sys, time, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interleaved import Solver, X_, Z_, Y_, NAME

LOSSES = [0.01, 0.05, 0.1, 0.2]


class PairSolver(Solver):
    def __init__(self, T, n, loss, matched_only):
        super().__init__(T, n, loss, allow_pauli=False)
        self.matched_only = matched_only

    def actions(self, A, B):
        acts = []
        for t in range(self.n):
            if (A[2] >> t) & 1 or A[0][t] == 0:
                continue
            va = self.V(t, A[0][t], A[1])
            if va == 0.0:
                continue
            for s in ([t] if self.matched_only else range(self.n)):
                if (B[2] >> s) & 1 or B[0][s] == 0:
                    continue
                vs = va * self.V(s, B[0][s], B[1])
                if vs == 0.0:
                    continue
                lost = (self.c_dead(A, t), self.c_dead(B, s))
                for P in (X_, Z_, Y_):
                    acts.append((("fuse", t, s, P), [(self.p_s, vs), (self.p_l, lost),
                                                     (self.p_f, (self.c_meas(A, t, P), self.c_meas(B, s, P)))]))
        return acts

    def traverse(self, dist, tol=1e-12):
        st = dict(unmatched_weight=0.0, unmatched_success=0.0, dists={}, root=None, root_best_matched=None)

        def go(A, B, w, depth):
            if w < 1e-14:
                return
            qv = self.q_values(A, B)
            if not qv:
                return
            vmax = max(v for v, _ in qv)
            m = [(v, a) for v, a in qv if a[1] == a[2]]
            mmax = max((v for v, _ in m), default=-1.0)
            a = max(m)[1] if mmax >= vmax - tol else max(qv)[1]
            if depth == 0:
                st["root"], st["root_value"], st["root_best_matched"] = (a[1], a[2], NAME[a[3]]), vmax, mmax
            _, t, s, P = a
            if t != s:
                st["unmatched_weight"] += w
                st["unmatched_success"] += w * self.p_s
                d = str(dist[t][s])
                st["dists"][d] = st["dists"].get(d, 0.0) + w
            go(self.c_dead(A, t), self.c_dead(B, s), w * self.p_l, depth + 1)
            go(self.c_meas(A, t, P), self.c_meas(B, s, P), w * self.p_f, depth + 1)

        go(*self.root(), 1.0, 0)
        return st


def job(nq, loss):
    import numpy as np, networkx as nx
    import bpp_graphs as BG, stabiliser_code as sc, tableau as ta
    sys.setrecursionlimit(20000)
    g = BG.graph(nq)
    adj = nx.to_numpy_array(g, nodelist=range(nq), dtype=np.uint16)
    T = np.asarray(ta.to_gf2_tableau(sc.create_graph_code(adj, code_node=0)[2]), dtype=np.uint8)
    n = T.shape[1] // 2
    sp = dict(nx.all_pairs_shortest_path_length(g))
    dist = [[sp[t + 1][s + 1] for s in range(n)] for t in range(n)]   # code qubit t = graph node t+1
    out = dict(nq=nq, loss=loss)
    for mo in (True, False):
        t0 = time.perf_counter()
        S = PairSolver(T, n, loss, matched_only=mo)
        try:
            r = dict(p_succ=S.W(*S.root()), states=S.count)
            if not mo:
                r.update(S.traverse(dist))
            r["seconds"] = time.perf_counter() - t0
        except MemoryError as e:
            r = dict(error=repr(e))
        out["matched" if mo else "any_pair"] = r
    return out


if __name__ == "__main__":
    os.nice(15)
    gb = int(os.environ.get("MEM_GB", 5))
    resource.setrlimit(resource.RLIMIT_AS, (gb << 30, gb << 30))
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
            m, a = r["matched"], r["any_pair"]
            print(nq, l, "matched", round(m.get("p_succ", -1), 6), "any", round(a.get("p_succ", -1), 6),
                  "root", a.get("root"), "root best matched", round(a.get("root_best_matched") or -1, 6),
                  "unmatched w", round(a.get("unmatched_weight", 0), 4), "dists", a.get("dists"),
                  a.get("states"), round(a.get("seconds", 0), 1), a.get("error", ""), flush=True)
