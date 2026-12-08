"""Rank stability across p for the pscan codes: correlations, swapped pairs, best code per p, crossings."""
import glob, json, sys
import numpy as np
from scipy.stats import spearmanr

out = sys.argv[1]
for fn in sorted(glob.glob(f"{out}/d*.json")):
    rows = [r for r in json.load(open(fn)) if r["routes"] > 0]
    PS = [k for k in rows[0] if k[0] == "0"]
    print(f"\n=== {fn.split('/')[-1]}: {len(rows)} codes, p = {PS}")
    ex = [r for r in rows if "V" in r["0.1"]]
    for k, grp in (("U", rows), ("TD", rows), ("V", ex)):
        ps = PS if k != "V" else ["0.1", "0.3"]
        X = np.array([[r[p][k] for p in ps] for r in grp])
        best = [int(np.argmax(X[:, j])) for j in range(len(ps))]
        rho = spearmanr(X[:, 0], X[:, -1]).correlation
        a, b = X[:, 0], X[:, -1]
        da, db = a[:, None] - a[None], b[:, None] - b[None]
        m = (np.abs(da) > 1e-9) & (np.abs(db) > 1e-9)
        disc = np.mean((da * db)[m] < 0)
        big = m & (np.abs(db) > 0.02)
        disc_big = np.mean((da * db)[big] < 0) if big.any() else 0.0
        top = lambda j, K=10: set(np.argsort(-X[:, j])[:K])
        print(f"{k:>2} ({len(grp)}): rho(p={ps[0]},{ps[-1]})={rho:.3f} swapped={disc:.3f} "
              f"swapped with gap>0.02 at p={ps[-1]}: {disc_big:.3f} top10 overlap={len(top(0) & top(-1)) / 10:.1f} "
              f"best index per p={best} (rank of p={ps[0]} best at p={ps[-1]}: {int((X[:, -1] > X[best[0], -1]).sum()) + 1})")
