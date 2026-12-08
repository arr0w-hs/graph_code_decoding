"""Summaries for csweep.py (policy) and cvalue.py (value error) per shrink factor c.

Usage: c_analyse.py CSWEEP_OUT CVALUE_OUT [SHORTFALL_C0]
SHORTFALL_C0 is the summed small-code shortfall of V_dc (c = 0), 0.0778 for
the fast V_dc; with it the policy table also prints shortfall from V*.
"""
import json, glob, sys, collections
import numpy as np

CS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)

pol = collections.defaultdict(dict)
for f in glob.glob(sys.argv[1] + "/*.json"):
    r = json.load(open(f))
    pol[r["c"]][(r["code"], r["p"])] = r["success"]
sf0 = float(sys.argv[3]) if len(sys.argv) > 3 else None
base = pol.get(0.0, {})
print("policy: summed small-code success relative to c = 0")
print(f"{'c':>5s} {'cells':>5s} {'gain':>8s} {'shortfall':>9s}  +better/-worse cells")
for c in sorted(pol):
    v = pol[c]
    common = [k for k in base if k in v]
    g = sum(v[k] - base[k] for k in common)
    nb = sum(v[k] > base[k] + 1e-9 for k in common)
    nw = sum(v[k] < base[k] - 1e-9 for k in common)
    sf = f"{sf0 - g:9.4f}" if sf0 is not None and len(common) == len(base) else " " * 9
    print(f"{c:5.2f} {len(v):5d} {g:+8.4f} {sf}  +{nb} -{nw}")

rows = []
for f in glob.glob(sys.argv[2] + "/*.json"):
    r = json.load(open(f))
    rows += [dict(x, code=r["code"], p=r["p"]) for x in r["rows"]]
if rows:
    print(f"\nvalue error against V* ({len(rows)} states; est = V_dc + c*eta*(lpx - U(S)))")
    print(f"{'c':>5s} {'kind':>8s} {'mean err':>9s} {'mean |err|':>10s} {'rms':>7s} {'est > V*':>9s}")
    for c in CS:
        for kind in ("reach", "uniform"):
            xs = [x for x in rows if x["kind"] == kind]
            V = np.array([x["V"] for x in xs])
            v = np.array([x["vdc"] for x in xs])
            us = np.array([x["US"] for x in xs])
            lpx = np.array([x["lpx"] for x in xs])
            eta = np.divide(v, us, out=np.zeros_like(v), where=us > 0)
            e = v + c * eta * (lpx - us) - V
            print(f"{c:5.2f} {kind:>8s} {e.mean():+9.4f} {np.abs(e).mean():10.4f} {np.sqrt((e ** 2).mean()):7.4f} {np.mean(e > 1e-9):9.1%}")
