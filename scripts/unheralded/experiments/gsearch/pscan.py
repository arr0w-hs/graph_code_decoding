"""Does the code ranking depend on p? Random layered graph codes on N = 10 nodes.

Input -> layers -> output, random edges between consecutive layers (each node keeps a
neighbour on both sides) and within layers; L layers give input-output distance L + 1.
Per code: U and T V_dc at PS, exact V* at VPS for the first NEXACT codes of each distance.
Usage: pscan.py OUT [workers]
"""
import json, os, sys, resource
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import networkx as nx

N = 10
PS = (0.05, 0.1, 0.2, 0.3, 0.4)
VPS = (0.1, 0.3)
NCODE, NEXACT = 200, 50


def layered(rng, L):
    while True:
        w = rng.multinomial(N - 2 - L, np.ones(L) / L) + 1
        if (w <= 4).all():
            break
    layers, k = [], 1
    for x in w:
        layers.append(list(range(k, k + x))); k += x
    g = nx.Graph()
    g.add_nodes_from(range(N))
    chain = [[0]] + layers + [[N - 1]]
    q, r = rng.uniform(0.4, 1.0), rng.uniform(0.0, 0.5)
    for a, b in zip(chain, chain[1:]):
        for u in a:
            for v in b:
                if rng.random() < q:
                    g.add_edge(u, v)
        for u in a:                                   # forward neighbour
            if not any(g.has_edge(u, v) for v in b):
                g.add_edge(u, int(rng.choice(b)))
        for v in b:                                   # backward neighbour
            if not any(g.has_edge(u, v) for u in a):
                g.add_edge(int(rng.choice(a)), v)
    for lay in layers:
        for i, u in enumerate(lay):
            for v in lay[i + 1:]:
                if rng.random() < r:
                    g.add_edge(u, v)
    return g


def codes(L, seed):
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < NCODE:
        g = layered(rng, L)
        h = g.copy()
        nx.set_node_attributes(h, {v: "i" if v == 0 else "o" if v == N - 1 else "m" for v in h}, "r")
        key = nx.weisfeiler_lehman_graph_hash(h, node_attr="r", iterations=4)
        if key in seen:
            continue
        seen.add(key)
        out.append(nx.to_numpy_array(g, dtype=np.uint16).astype(int).tolist())
    return out


def job(A, exact):
    os.nice(15)
    cap = min(4 << 30, resource.getrlimit(resource.RLIMIT_AS)[1] % (1 << 62) or 4 << 30)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    from gcd.unheralded import study as ST
    from gcd.unheralded import core as U
    from gcd.unheralded.values import lookdc
    import pilot                      # sibling script in this folder
    T = ST._graph_T(np.array(A))
    n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    P = lookdc.LookDcPolicy(tab, k=2, inner_top=None, trust_output=False)
    live, clear = np.ones(len(tab), bool), np.int64(0)
    r = dict(adj=A, routes=len(tab), edges=int(np.sum(A)) // 2)
    for p in PS:
        r[str(p)] = dict(TD=P._look(live, clear, p, 2, ())[0], U=pilot.u_root(P, tab, p))
    if exact:
        for p in VPS:
            r[str(p)]["V"] = U.exact_optimum(tab, p, trust_output=False, exact_done=True)[0]
    return r


if __name__ == "__main__":
    out = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    os.makedirs(out, exist_ok=True)
    for L in (3, 4):
        fn = f"{out}/d{L + 1}.json"
        if os.path.exists(fn):
            continue
        cs = codes(L, seed=L)
        rows = []
        with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
            futs = [ex.submit(job, A, i < NEXACT) for i, A in enumerate(cs)]
            for f in as_completed(futs):
                try:
                    rows.append(f.result())
                except Exception as e:
                    print("FAILED", repr(e), flush=True)
        json.dump(rows, open(fn, "w"))
        print(f"d={L + 1}: {len(rows)} codes", flush=True)
