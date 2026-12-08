"""Pilot code search: every connected graph on N nodes (nauty geng), every (input, output) pair up to isomorphism.

Node 0 is the input (measured out by create_graph_code), the last node the
output (target). Per candidate and loss rate: exact V*, V_dc and T V_dc at the
root, and exact U (some route fully survives).
Usage: pilot.py OUT [NMAX] [workers] [mindist] [NMIN]
"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import networkx as nx

PS = (0.1, 0.2, 0.3)
GENG = os.path.expanduser("~/miniconda3/envs/nauty/bin/geng")
CHUNK = 150


def candidates(N, mindist=1):
    """Adjacency matrices (input 0, output N-1), one per isomorphism class of (graph, input, output).

    Graphs come from nauty's geng (non-isomorphic, connected); ordered (input, output) pairs at
    distance >= mindist are reduced by the graph's automorphisms.
    """
    import subprocess
    from networkx.algorithms.isomorphism import GraphMatcher
    g6 = subprocess.run([GENG, "-c", "-q", str(N)], capture_output=True, check=True).stdout.split()
    out = []
    for line in g6:
        g = nx.from_graph6_bytes(line)
        if nx.diameter(g) < mindist:
            continue
        D = dict(nx.all_pairs_shortest_path_length(g))
        auts = list(GraphMatcher(g, g).isomorphisms_iter())
        seen = set()
        for i in g:
            for o in g:
                if i == o or D[i][o] < mindist or (i, o) in seen:
                    continue
                seen.update((a[i], a[o]) for a in auts)
                order = [i] + [v for v in g if v not in (i, o)] + [o]
                out.append(nx.to_numpy_array(g, nodelist=order, dtype=np.uint16).astype(int).tolist())
    return out


def u_root(P, tab, p):
    from gcd.unheralded import core as U
    n = tab.n
    m = U._minimal_sets(P.req0)
    unt = [q for q in range(n) if q != tab.target]
    k = len(unt)
    pats = np.arange(1 << k)
    Lb = np.zeros(1 << k, np.int64)
    for j, q in enumerate(unt):
        Lb |= ((pats >> j) & 1).astype(np.int64) << q
    nl = np.array([bin(x).count("1") for x in range(1 << k)])
    surv = ((Lb[:, None] & m[None, :]) == 0).any(axis=1)
    return float((p ** nl * (1 - p) ** (k - nl))[surv].sum())


def job(adjs):
    os.nice(15)
    cap = min(4 << 30, resource.getrlimit(resource.RLIMIT_AS)[1] % (1 << 62) or 4 << 30)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import lookdc
    rows = []
    for A in adjs:
        T = ST._graph_T(np.array(A))
        n = T.shape[1] // 2
        tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
        r = dict(adj=A, N=len(A), edges=int(np.sum(A)) // 2, routes=len(tab))
        if len(tab) == 0:
            for p in PS:
                r[str(p)] = dict(V=0.0, D=0.0, TD=0.0, U=0.0)
            rows.append(r); continue
        P = lookdc.LookDcPolicy(tab, k=2, inner_top=None, trust_output=False)
        live, clear = np.ones(len(tab), bool), np.int64(0)
        for p in PS:
            v, _ = U.exact_optimum(tab, p, trust_output=False, exact_done=True)
            r[str(p)] = dict(V=v, D=P.vdc(live, clear, p), TD=P._look(live, clear, p, 2, ())[0], U=u_root(P, tab, p))
        rows.append(r)
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    os.makedirs(out, exist_ok=True)
    mindist = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    nmin = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    for N in range(nmin, nmax + 1):
        fn = f"{out}/N{N}.json"
        if os.path.exists(fn):
            continue
        t0 = time.perf_counter()
        cands = candidates(N, mindist)
        print(f"N={N}: {len(cands)} candidates ({time.perf_counter() - t0:.0f} s to enumerate)", flush=True)
        rows = []
        with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
            futs = [ex.submit(job, cands[i:i + CHUNK]) for i in range(0, len(cands), CHUNK)]
            for f in as_completed(futs):
                try:
                    rows += f.result()
                except Exception as e:
                    print("FAILED", repr(e), flush=True)
        json.dump(rows, open(fn, "w"))
        print(f"N={N}: done in {time.perf_counter() - t0:.0f} s", flush=True)
