"""First comparison: k=2 logicals jointly encoded in N code qubits vs two separate
single-logical codes with N/2 code qubits each (best one, found exhaustively).

  baseline N     best_{graphs on N/2+1 nodes, any input} p1(loss)^2
  joint N        hill climbing over graphs on N+2 nodes (inputs 0, 1, not adjacent),
                 objective p_succ at LOSS0 (conservative), start points: union of the
                 best separate codes (= baseline) and random graphs.
Usage: multi_search.py N SECONDS OUT.json
"""
import json, os, sys, time, random, resource
import numpy as np, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multi_logical as ML

LOSSES = [0.01, 0.05, 0.1, 0.2]
LOSS0 = 0.1


def single_best(n):
    best = {}
    for g in nx.graph_atlas_g():
        if g.number_of_nodes() != n + 1 or not nx.is_connected(g):
            continue
        for inp in range(n + 1):
            order = [inp] + [v for v in range(n + 1) if v != inp]
            adj = nx.to_numpy_array(g, nodelist=order, dtype=np.uint8)
            try:
                for l in LOSSES:
                    v, _ = ML.p_succ(adj, 1, l)
                    if v > best.get(l, (-1,))[0]:
                        best[l] = (v, adj.tolist())
            except ValueError:
                pass
    return best


def union(a, b):
    a, b = np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)
    na, nb = a.shape[0], b.shape[0]
    order = [0, na] + list(range(1, na)) + [na + i for i in range(1, nb)]
    M = np.zeros((na + nb, na + nb), dtype=np.uint8)
    M[:na, :na], M[na:, na:] = a, b
    return M[np.ix_(order, order)]


def score(adj, loss=LOSS0, opt=False):
    try:
        return ML.p_succ(adj, 2, loss, opt)[0]
    except ValueError:
        return -1.0


def search(N, seconds, start, rng):
    V = N + 2
    pairs = [(i, j) for i in range(V) for j in range(i + 1, V) if (i, j) != (0, 1)]
    t_end = time.time() + seconds
    best_adj, best_v, evals = None, -1.0, 0
    seen = {}
    starts = [start]
    while time.time() < t_end:
        if starts:
            cur = np.array(starts.pop(), dtype=np.uint8)
        else:
            cur = np.zeros((V, V), dtype=np.uint8)
            for i, j in pairs:
                if rng.random() < 0.4:
                    cur[i, j] = cur[j, i] = 1
        cv = score(cur)
        evals += 1
        stall = 0
        while stall < 2 * len(pairs) and time.time() < t_end:
            i, j = rng.choice(pairs)
            nxt = cur.copy()
            nxt[i, j] ^= 1
            nxt[j, i] ^= 1
            key = nxt.tobytes()
            v = seen.get(key)
            if v is None:
                v = score(nxt)
                seen[key] = v
                evals += 1
            if v > cv + 1e-12:
                cur, cv, stall = nxt, v, 0
            else:
                stall += 1
                if v >= cv - 1e-12:
                    cur = nxt                       # plateau move
            if cv > best_v:
                best_v, best_adj = cv, cur.copy()
                print(f"  N={N} best {best_v:.6f} evals {evals}", flush=True)
    return best_adj, best_v, evals


if __name__ == "__main__":
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (5 << 30, 5 << 30))
    sys.setrecursionlimit(100000)
    N, seconds, fn = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    rng = random.Random(N)
    t0 = time.time()
    sb = single_best(N // 2)
    base = {l: sb[l][0] ** 2 for l in LOSSES}
    print(f"N={N} baseline (best n={N//2} code squared):", {l: round(v, 6) for l, v in base.items()}, flush=True)
    start = union(sb[LOSS0][1], sb[LOSS0][1])
    adj, v, evals = search(N, seconds, start, rng)
    out = dict(N=N, baseline=base, single_best={l: sb[l][0] for l in LOSSES},
               joint_adj=adj.tolist(), evals=evals,
               joint={l: score(adj, l) for l in LOSSES},
               joint_optimistic={l: score(adj, l, True) for l in LOSSES},
               seconds=time.time() - t0)
    json.dump(out, open(fn, "w"), indent=1)
    print(f"N={N} joint (conservative):", {l: round(x, 6) for l, x in out["joint"].items()})
    print(f"N={N} joint (optimistic):  ", {l: round(x, 6) for l, x in out["joint_optimistic"].items()})
    print(f"N={N} edges:", [(i, j) for i in range(N + 2) for j in range(i + 1, N + 2) if adj[i][j]], "evals", evals, flush=True)
