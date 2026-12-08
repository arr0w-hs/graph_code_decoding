import json, glob, re, collections, sys
from gcd.paths import RESULTS
S = sys.argv[1]
fn = lambda c: re.sub(r"[^A-Za-z0-9]", "_", c)
R = collections.defaultdict(dict)
for f in glob.glob(S + "/*.json"):
    d = json.load(open(f)); R[(d["code"], d["p"])][(d["value"], d["k"])] = d["success"]
tot = collections.defaultdict(float); cnt = collections.Counter()
ks = sorted({k for r in R.values() for (_, k) in r})
print(f"{'code':16s}{'p':>4s} " + " ".join(f"{v}{k:>1d}".rjust(9) for k in [1] + ks for v in ("cov", "lpx")))
for (c, p), r in sorted(R.items()):
    base = f"{RESULTS}/value_rollout/small/{fn(c)}_p{p}_"
    o = json.load(open(base + "optimum.json"))["success"]
    r[("cov", 1)] = json.load(open(base + "k1-cov.json"))["success"]
    r[("lpx", 1)] = json.load(open(base + "k1-lpx.json"))["success"]
    line = f"{c:16s}{p:4.1f} "
    for k in [1] + ks:
        for v in ("cov", "lpx"):
            x = r.get((v, k))
            line += f"{x - o:+9.4f}" if x is not None else f"{'-':>9s}"
            if x is not None:
                tot[(v, k)] += o - x; cnt[(v, k)] += 1
    print(line)
print("\nsummed shortfall (cells):")
for k in [1] + ks:
    print(f"  k={k}: cov {tot[('cov', k)]:.3f} ({cnt[('cov', k)]})   lpx {tot[('lpx', k)]:.3f} ({cnt[('lpx', k)]})")
