"""Describe the optimal fuse-first policy: output order, failure bases, Pauli phase."""
import os, sys, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, networkx as nx
import bpp_graphs as BG, stabiliser_code as sc, tableau as ta
from interleaved import Solver, NAME, X_, Z_, Y_

resource.setrlimit(resource.RLIMIT_AS, (int(os.environ.get("MEM_GB", 4)) << 30,) * 2)
os.nice(15)
sys.setrecursionlimit(20000)


def describe(nq, loss):
    g = BG.graph(nq)
    adj = nx.to_numpy_array(g, nodelist=range(nq), dtype=np.uint16)
    T = np.asarray(ta.to_gf2_tableau(sc.create_graph_code(adj, code_node=0)[2]), dtype=np.uint8)
    n = T.shape[1] // 2
    S = Solver(T, n, loss, allow_pauli=False)
    A = S.root()[0]
    v = S.W(A, A)
    # code qubit q is graph node q+1; node 0 is the input
    deg = {q: g.degree(q + 1) for q in range(n)}
    nbr_in = {q: g.has_edge(0, q + 1) for q in range(n)}
    single = {q: S.V(q, A[0][q], 0) for q in range(n)}
    print(f"\nnq={nq} (n={n}) loss={loss}: p_succ={v:.4f}")
    print("  code qubit: degree, adjacent to input, single-code value V_t at the root")
    print("  " + "  ".join(f"{q}:{deg[q]}{'*' if nbr_in[q] else ''}:{single[q]:.3f}" for q in range(n)))

    def best(A, B):
        qv = S.q_values(A, B)
        return max(qv)[1] if qv else None

    for label, branch in (("all fail", "f"), ("all lost", "l")):
        A2, chain = A, []
        while True:
            a = best(A2, A2)
            if a is None:
                break
            _, t, P = a
            chain.append(f"{t}" + (f"[{NAME[P]}]" if branch == "f" else ""))
            A2 = S.c_meas(A2, t, P) if branch == "f" else S.c_dead(A2, t)
        print(f"  {label:8s}: " + " -> ".join(chain))

    # Pauli phase after success at the first output: expected #measurements
    t0 = best(A, A)[1]
    tt = S.tg[t0]

    def meas(live, done, memo={}):
        if live == 0:
            return 0.0
        need = S.needed(tt, live)
        done &= need
        if need & ~done == 0:
            return 0.0
        k = (live, done)
        if k in memo:
            return memo[k]
        bestv, arg = -1, None
        for q in range(n):
            if not (need >> q) & 1 or (done >> q) & 1:
                continue
            for P in (X_, Z_, Y_):
                if live & ~tt.notneed[q] & tt.keep[q][P]:
                    x = S.eta * S.V(t0, live & tt.keep[q][P], done | 1 << q) + S.eps * S.V(t0, live & tt.notouch[q], done)
                    if x > bestv + 1e-12:
                        bestv, arg = x, (q, P)
        if arg is None or bestv <= 0:
            memo[k] = 0.0
            return 0.0
        q, P = arg
        r = 1 + S.eta * meas(live & tt.keep[q][P], done | 1 << q) + S.eps * meas(live & tt.notouch[q], done)
        memo[k] = r
        return r

    print(f"  after success at {t0}: V={single[t0]:.4f}, expected Pauli measurements per code {meas(A[0][t0], 0):.2f}")


if __name__ == "__main__":
    for nq in map(int, sys.argv[2:]):
        describe(nq, float(sys.argv[1]))
