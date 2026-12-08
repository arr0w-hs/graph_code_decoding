import json, glob, sys, numpy as np

files = sorted(glob.glob(sys.argv[1] + "/*.json"))
allg, allp = [], []
data = []
for f in files:
    d = json.load(open(f)); R = d["rows"]
    a = {k: np.array([x[k] for x in R]) for k in R[0]}
    data.append((d["code"], d["p"], a))
    allg.append(a["U"] - a["V"]); allp.append(a["pen"])
g, pn = np.concatenate(allg), np.concatenate(allp)
cfit = float((g * pn).sum() / max((pn * pn).sum(), 1e-30))
print(f"pooled: states {len(g)}, gap>1e-4 in {np.mean(g > 1e-4) * 100:.1f}%, corr(gap, pen) {np.corrcoef(g, pn)[0, 1]:.3f}, fitted c {cfit:.3f}")
print(f"  gap>0 & pen=0: {np.mean((g > 1e-4) & (pn < 1e-9)) * 100:.1f}%   gap=0 & pen>0: {np.mean((g < 1e-6) & (pn > 1e-4)) * 100:.1f}%")
hdr = ["U", "lpx", "cov", "cluster", "st(U,1)", "st(lpx,1)", f"st(lpx,{cfit:.2f})"]
print(f"\n{'code':16s}{'p':>4s}{'gap':>8s}{'pen':>8s}{'corr':>6s} | mean |V_est - V*|: " + "".join(f"{h:>12s}" for h in hdr))
tot = {h: [] for h in hdr}
for code, p, a in data:
    gap = a["U"] - a["V"]
    corr = np.corrcoef(gap, a["pen"])[0, 1] if gap.std() > 0 and a["pen"].std() > 0 else float("nan")
    est = {"U": a["U"], "lpx": a["lpx"], "cov": a["cov"], "cluster": a["cluster"],
           "st(U,1)": np.maximum(a["cluster"], a["U"] - a["pen"]),
           "st(lpx,1)": np.maximum(a["cluster"], a["lpx"] - a["pen"]),
           hdr[-1]: np.maximum(a["cluster"], a["lpx"] - cfit * a["pen"])}
    err = {h: np.abs(est[h] - a["V"]) for h in hdr}
    for h in hdr:
        tot[h].append(err[h])
    print(f"{code:16s}{p:4.1f}{gap.mean():8.4f}{a['pen'].mean():8.4f}{corr:6.2f} | {'':19s}" + "".join(f"{err[h].mean():12.4f}" for h in hdr))
print("\npooled mean |V_est - V*|: " + "  ".join(f"{h} {np.concatenate(tot[h]).mean():.4f}" for h in hdr))
