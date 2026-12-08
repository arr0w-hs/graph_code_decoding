import json, glob, sys, collections

rows = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/*.json"))]
tot = collections.defaultdict(lambda: [0.0, 0.0, 0])
print(f"{'code':16s}{'pool':>12s}{'size':>7s} | per p: cov - opt / lpx - opt (within the pool)")
for r in sorted(rows, key=lambda r: (r["kind"], r["limit"], r["code"])):
    key = f"{r['kind']}{r['limit']}"
    line = f"{r['code']:16s}{key:>12s}{r['pool']:7d} |"
    for p, x in r["res"].items():
        c, l = x["cov"] - x["optimum"], x["lpx"] - x["optimum"]
        tot[key][0] += -c; tot[key][1] += -l; tot[key][2] += 1
        line += f"  {p}: {c:+.4f} / {l:+.4f}"
    print(line)
print("\nsummed shortfall from the in-pool optimum (cov, lpx, cells):")
for k, (c, l, m) in sorted(tot.items()):
    print(f"  {k:10s} cov {c:.3f}  lpx {l:.3f}  ({m} cells)")
