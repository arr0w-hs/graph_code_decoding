"""eta = V_dc(S)/U(S) against eta* = (V* - V_dc(S)) / (lpx - U(S)) per route limit dm.

Only states whose outside mass lpx - U(S) exceeds MIN at that dm count; the
error is weighted by the outside mass, since that is what eta multiplies.
eta* also absorbs V_dc's own shortfall within S, so it overstates the outside
routes' efficiency by the same kind of amount at every dm.
Usage: etascan_analyse.py OUT [MIN]
"""
import json, glob, sys
import numpy as np

DMS = (4, 6, 8, 12)
MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
rows = []
for f in glob.glob(sys.argv[1] + "/*.json"):
    r = json.load(open(f))
    rows += [dict(x, code=r["code"], p=r["p"]) for x in r["rows"]]
print(f"{len(rows)} states, outside mass > {MIN}")
print(f"{'kind':>8s} {'dm':>3s} {'states':>6s} {'mean |S|':>8s} {'out mass':>8s} {'eta':>6s} {'eta*':>6s} "
      f"{'w|eta-eta*|':>11s} {'eta<eta*':>8s} {'value err':>9s}")
for kind in ("reach", "uniform"):
    for dm in DMS:
        xs = [x for x in rows if x["kind"] == kind and x["lpx"] - x[f"US{dm}"] > MIN and x[f"US{dm}"] > 0]
        if not xs:
            print(f"{kind:>8s} {dm:3d} {0:6d}"); continue
        V = np.array([x["V"] for x in xs]); v = np.array([x[f"vdc{dm}"] for x in xs])
        us = np.array([x[f"US{dm}"] for x in xs]); lpx = np.array([x["lpx"] for x in xs])
        m = np.array([x[f"m{dm}"] for x in xs])
        out = lpx - us
        eta, etas = v / us, (V - v) / out
        w = out / out.sum()
        err = v + eta * out - V                     # c = 1 value error on these states
        print(f"{kind:>8s} {dm:3d} {len(xs):6d} {m.mean():8.2f} {out.mean():8.4f} {np.sum(w * eta):6.3f} "
              f"{np.sum(w * etas):6.3f} {np.sum(w * np.abs(eta - etas)):11.3f} {np.mean(eta < etas):8.1%} {err.mean():+9.4f}")
