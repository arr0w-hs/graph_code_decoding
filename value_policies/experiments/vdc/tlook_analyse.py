"""Lookahead on V_dc against V*: ordering check, slack closed per step, and extrapolations.

Estimates of V* from the sequence V, TV, T^2 V (R1 = TV - V, R2 = T^2V - TV):
  aitken   T^2V + R2^2 / (R1 - R2), when R1 > R2 (else T^2V)
  geo      V + R1 / (1 - rho), rho the pooled reach-weighted median of R2/R1
           over states with R1 > 1e-6 (leave-one-code-out)
All estimates are clipped to [T^2V, 1]. Usage: tlook_analyse.py OUT
"""
import json, glob, sys, collections
import numpy as np

rows = []
for f in glob.glob(sys.argv[1] + "/*.json"):
    r = json.load(open(f))
    rows += [dict(x, code=r["code"], p=r["p"]) for x in r["rows"]]
T = np.array([x["T"] for x in rows]); V = np.array([x["V"] for x in rows])
code = np.array([x["code"] for x in rows]); kind = np.array([x["kind"] for x in rows])
R1, R2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 1]
print(f"{len(rows)} states; ordering violations: V>TV {np.sum(R1 < -1e-12)}, TV>T2V {np.sum(R2 < -1e-12)}, "
      f"T2V>V* {np.sum(T[:, 2] > V + 1e-12)}")

aitken = np.where(R1 - R2 > 1e-12, T[:, 2] + R2 ** 2 / np.maximum(R1 - R2, 1e-300), T[:, 2])
geo = np.empty(len(rows))
for c in np.unique(code):
    m = (code != c) & (R1 > 1e-6)
    rho = float(np.median(np.clip(R2[m] / R1[m], 0, 0.95))) if m.any() else 0.0
    sel = code == c
    geo[sel] = T[sel, 0] + R1[sel] / (1 - rho)
ests = {"V (V_dc)": T[:, 0], "TV": T[:, 1], "T2V": T[:, 2],
        "aitken": np.clip(aitken, T[:, 2], 1), "geo": np.clip(geo, T[:, 2], 1)}

for k in ("reach", "uniform"):
    sel = kind == k
    print(f"\n{k}: {sel.sum()} states")
    print(f"  {'estimate':10s} {'mean V*-est':>11s} {'mean |err|':>10s} {'rms':>7s} {'est>V*':>7s}")
    for name, e in ests.items():
        d = V[sel] - e[sel]
        print(f"  {name:10s} {d.mean():+11.5f} {np.abs(d).mean():10.5f} {np.sqrt((d ** 2).mean()):7.4f} {np.mean(d < -1e-9):7.1%}")
    slack = V[sel] - T[sel, 0]
    big = slack > 1e-4
    if big.any():
        f1 = (R1[sel][big]) / slack[big]; f2 = (T[sel, 2][big] - T[sel, 0][big]) / slack[big]
        print(f"  states with slack > 1e-4: {big.sum()}; share of slack closed: TV median {np.median(f1):.2f}, "
              f"T2V median {np.median(f2):.2f}; R2/R1 median {np.median(R2[sel][big] / np.maximum(R1[sel][big], 1e-300)):.2f}")

print("\nper code (reach): mean V*-V, V*-TV, V*-T2V, V*-aitken")
for c in np.unique(code):
    sel = (code == c) & (kind == "reach")
    print(f"  {c:16s} {np.mean(V[sel]-T[sel,0]):.5f} {np.mean(V[sel]-T[sel,1]):.5f} {np.mean(V[sel]-T[sel,2]):.5f} "
          f"{np.mean(V[sel]-ests['aitken'][sel]):+.5f}")
