"""Best codes per N, input-output distance and p, and how well V_dc / T V_dc / U rank them against exact V*.

With input and output adjacent the logical X is already X_out, so V* = 1 - p^(N-2)
is reached trivially; the distance groups separate genuine transport codes.
"""
import glob, json, sys
import numpy as np
import networkx as nx
from scipy.stats import spearmanr

out = sys.argv[1]
for fn in sorted(glob.glob(f"{out}/N*.json")):
    print(fn)
    rows = [r for r in json.load(open(fn)) if r["routes"] > 0]
    if not rows:
        continue
    N = rows[0]["N"]
    for r in rows:
        r["dist"] = nx.shortest_path_length(nx.from_numpy_array(np.array(r["adj"])), 0, N - 1)
    for d in sorted({r["dist"] for r in rows}):
        grp = [r for r in rows if r["dist"] == d]
        print(f"\n=== N={N} dist={d} ({len(grp)} candidates with routes)")
        for p in ("0.1", "0.2", "0.3"):
            V = np.array([r[p]["V"] for r in grp])
            best = V.max()
            line = f"p={p} best V*={best:.4f} ({int((V > best - 1e-9).sum())} tie)"
            for k in ("D", "TD", "U"):
                x = np.array([r[p][k] for r in grp])
                pick = V[np.flatnonzero(x > x.max() - 1e-12)]
                rho = spearmanr(x, V).correlation if len(grp) > 2 and np.ptp(V) > 0 else float("nan")
                line += f" | {k}: rho={rho:.3f} pick={pick.min():.4f}"
                if k != "U":
                    line += f" gap={np.max(V - x):.4f}"
            print(line)
            TD, Uu = (np.array([r[p][k] for r in grp]) for k in ("TD", "U"))
            surv = Uu >= TD.max() - 1e-12          # not pruned by U < best certified lower bound
            opt = V > best - 1e-9
            print(f"   prune: {int(surv.sum())} survive U >= max T V_dc, {int(opt.sum())} optimal, "
                  f"all optimal survive: {bool(surv[opt].all())}, U - V* at optimum: {np.max((Uu - V)[opt]):.4f}")
            for i in np.argsort(-V)[:2]:
                A = np.array(grp[i]["adj"])
                ed = [(a, b) for a in range(N) for b in range(a + 1, N) if A[a, b]]
                print(f"   V*={V[i]:.4f} D={grp[i][p]['D']:.4f} TD={grp[i][p]['TD']:.4f} U={grp[i][p]['U']:.4f} routes={grp[i]['routes']} edges={ed}")
