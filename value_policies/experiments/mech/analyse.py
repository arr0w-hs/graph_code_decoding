import json, glob, sys, numpy as np

F = ("cmass", "jac", "short", "nmin", "U", "cov")
pooled = {f: [] for f in F}
print(f"{'code':16s}{'p':>4s}{'dis':>5s}{'dec':>6s} | mean (cov choice - U choice), [% where cov's choice is larger]")
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f)); R = d["rows"]
    if not R:
        continue
    line = f"{d['code']:16s}{d['p']:4.1f}{len(R):5d}{d['decisions']:6d} |"
    for k in F:
        diff = np.array([r["cov_choice"][k] - r["u_choice"][k] for r in R], float)
        pooled[k].append(diff)
        line += f" {k} {diff.mean():+.4f} [{100 * np.mean(diff > 1e-12):3.0f}%]"
    print(line)
print("\npooled over all disagreements:")
for k in F:
    d = np.concatenate(pooled[k])
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"  {k:6s} mean diff {d.mean():+.4f} +- {se:.4f}   cov's choice larger in {100 * np.mean(d > 1e-12):.0f}%, smaller in {100 * np.mean(d < -1e-12):.0f}%  (n={len(d)})")
