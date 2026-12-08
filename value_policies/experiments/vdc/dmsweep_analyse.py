"""Small-code success per (variant, dm) from dmsweep.py, summed over cells, relative to D at dm=8.

Usage: dmsweep_analyse.py DMSWEEP_OUT [SHORTFALL_D8]
With the summed shortfall of D at dm=8 (0.082 in the V_dc runs), also prints
the summed shortfall from V* of every row.
"""
import json, glob, sys, collections
rows = [json.load(open(f)) for f in glob.glob(sys.argv[1] + "/*.json")]
sf8 = float(sys.argv[2]) if len(sys.argv) > 2 else None
tab = collections.defaultdict(dict)
for r in rows:
    tab[(r["var"], r["dm"])][(r["code"], r["p"])] = r["success"]
base = tab[("D", 8)]
cells = sorted(base)
print(f"{'var':3s} {'dm':>3s} {'cells':>5s} {'gain vs D8':>10s} {'shortfall':>9s}  cells changed vs D8 (+better/-worse)")
for (var, dm), v in sorted(tab.items()):
    common = [c for c in cells if c in v]
    g = sum(v[c] - base[c] for c in common)
    nb = sum(v[c] > base[c] + 1e-9 for c in common)
    nw = sum(v[c] < base[c] - 1e-9 for c in common)
    sf = f"{sf8 - g:9.4f}" if sf8 is not None and len(common) == len(cells) else " " * 9
    print(f"{var:3s} {dm:3d} {len(v):5d} {g:+10.4f} {sf}  +{nb} -{nw}")
