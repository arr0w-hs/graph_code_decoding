import json, glob, os, sys, numpy as np
S = sys.argv[1]
base = S + "/lpxdiag/pol"
for var in ("DE", "D"):
    for other in ("cov", "lpx"):
        diffs, n = [], 0
        for f in sorted(glob.glob(f"{S}/vdc/pol/large_*_{var}.json")):
            d = json.load(open(f))
            g = f"{base}/{d['code'].replace(' ', '_')}_{d['p']}_{other}.json"
            if not os.path.exists(g): continue
            o = json.load(open(g))["ok"]
            k = min(len(o), len(d["ok"]))
            diffs.append(np.array(d["ok"][:k]) - np.array(o[:k])); n += 1
        if not diffs: continue
        cell = [x.mean() for x in diffs]
        # per-cell mean, SE from paired per-cell variances
        se = np.sqrt(sum(x.var(ddof=1) / len(x) for x in diffs)) / len(diffs)
        print(f"{var} vs {other}: {np.mean(cell):+.4f} +- {se:.4f}  ({n} cells)")
