import json, glob, sys, collections, numpy as np

V = ("cov", "lp", "ie", "lpx")
EPS = 0.002          # U-score gaps below this count as "equal" (MC noise)
tot = collections.defaultdict(list)
print(f"{'code':16s}{'p':>4s}{'dec':>5s}{'U':>6s} | bias V-U  " + "".join(f"{v:>7s}" for v in V)
      + f" {'ie%':>5s} | U-regret " + "".join(f"{v:>7s}" for v in V) + " | wrong-order% " + "".join(f"{v:>6s}" for v in V))
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f)); R = d["rows"]
    if not R:
        continue
    ch = [c for r in R for c in r["children"]]
    U = np.array([c["U"] for c in ch])
    bias = {v: np.mean([c[v] - c["U"] for c in ch]) for v in V}
    iewin = np.mean([c["ie"] >= c["lp"] for c in ch]) * 100
    reg = {v: [] for v in V}; wrong = {v: [0, 0] for v in V}
    for r in R:
        u = np.array(r["scores"]["U"])
        for v in V:
            s = np.array(r["scores"][v])
            top = np.flatnonzero(np.isclose(s, s.max(), atol=1e-12))
            reg[v].append(u.max() - u[top].mean())
            for i in range(len(u)):
                for j in range(i + 1, len(u)):
                    du = u[i] - u[j]
                    if abs(du) < EPS:
                        continue
                    ds = s[i] - s[j]
                    wrong[v][1] += 1
                    wrong[v][0] += (ds * du < 0) + 0.5 * (abs(ds) < 1e-12)
            tot[v].append(reg[v][-1])
    print(f"{d['code']:16s}{d['p']:4.1f}{len(R):5d}{U.mean():6.3f} | {'':9s}" + "".join(f"{bias[v]:+7.3f}" for v in V)
          + f" {iewin:5.0f} | {'':8s}" + "".join(f"{np.mean(reg[v]):7.4f}" for v in V)
          + " | " + " " * 13 + "".join(f"{100 * wrong[v][0] / max(wrong[v][1], 1):6.1f}" for v in V))
print("\nmean U-regret per decision, pooled: " + "  ".join(f"{v} {np.mean(tot[v]):.4f}" for v in V))
