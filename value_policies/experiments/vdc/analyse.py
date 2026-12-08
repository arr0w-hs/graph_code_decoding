import json, glob, sys, numpy as np

E = ("D", "F", "L", "cluster", "cov", "lpx", "U")
print(f"{'code':16s}{'p':>4s}{'kind':>8s}{'n':>6s}{'viol':>6s} | mean (V* - est); for U: U - V*  " + "".join(f"{e:>9s}" for e in E) + " | F>=L%  F>=cl%")
tot = {(k, e): [] for k in ("reach", "uniform") for e in E}
viol = 0
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f))
    for kind in ("reach", "uniform"):
        R = [x for x in d["rows"] if x["kind"] == kind]
        if not R:
            continue
        a = {k: np.array([x[k] for x in R]) for k in ("V",) + E}
        v = int((a["D"] > a["V"] + 1e-9).sum()); viol += v
        line = f"{d['code']:16s}{d['p']:4.1f}{kind:>8s}{len(R):6d}{v:6d} | {'':30s}"
        for e in E:
            g = a["V"] - a[e] if e != "U" else a["U"] - a["V"]
            tot[(kind, e)].append(g)
            line += f"{g.mean():9.4f}"
        line += f" | {100 * np.mean(a['D'] >= a['F'] - 1e-12):5.0f} {100 * np.mean(a['F'] >= a['cluster'] - 1e-12):5.0f}"
        print(line)
print(f"\nviolations of V_dc <= V*: {viol}")
for kind in ("reach", "uniform"):
    print(f"pooled {kind:8s}: " + "  ".join(f"{e} {np.concatenate(tot[(kind, e)]).mean():.4f}" for e in E))
