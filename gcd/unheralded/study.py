"""Comparison of k=1 / k=2 rollouts with different value functions (unheralded loss).

    python value_rollout_study.py prep          # pools and heralded references
    python value_rollout_study.py small         # exact, full tables
    python value_rollout_study.py large         # replenished pools, 200 draws
    python value_rollout_study.py gexp V1 V2    # expanding-g, two value functions
    python value_rollout_study.py labels L...   # chosen policies on the large codes
                                                # (k2-<value>-best: inner_top=10)

Every job (code x loss rate x policy) writes its own JSON file under
`results/value_rollout/`, and finished jobs are skipped, so an interrupted run
resumes where it stopped. Workers run at low priority, single-threaded, with a
memory cap, because this is meant to run on a laptop alongside other work.

Convention throughout: trust_output=False, g=3.
"""

import contextlib
import io
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from gcd.paths import RESULTS

OUT = RESULTS / "value_rollout"
PS = (0.1, 0.2, 0.3)
G = 3
TRIALS = 200
WORKERS = 4
MEM_LIMIT = 4 * 1024 ** 3
POOL_ITERS = 20000
POOL_LIMIT = 1500

# (label, value kind, keyword arguments)
VALUES = [("short", "short", {}), ("div0", "div", {"tau": 0.0}),
          ("div0.5", "div", {"tau": 0.5}), ("lin0.25", "lin", {"lam": 0.25}),
          ("lin0.5", "lin", {"lam": 0.5}), ("lin0.75", "lin", {"lam": 0.75}),
          ("geo0.5", "geo", {"lam": 0.5}), ("cov", "cov", {}), ("lp", "lp", {}),
          ("lpx", "lpx", {}), ("flow", "flow", {})]


def _init_worker():
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    try:
        os.nice(15)
    except OSError:
        pass
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))


# --------------------------------------------------------------------------
# codes
# --------------------------------------------------------------------------
def _graph_T(adj):
    import stabiliser_code as sc
    import tableau as ta
    _, _, T = sc.create_graph_code(np.asarray(adj, dtype=np.uint16), code_node=0)
    return np.asarray(ta.to_gf2_tableau(T), dtype=np.uint8)


def _surface_T(d):
    import tableau as ta
    from code_importer import rotated_surface_code
    return np.asarray(ta.to_gf2_tableau(rotated_surface_code(d)[2]), dtype=np.uint8)


def small_codes():
    from spf_graphs import crazy_graph, square_lattice, hexagonal_lattice
    return {"crazy(2,3)": _graph_T(crazy_graph(2, 3)),
            "crazy(2,4)": _graph_T(crazy_graph(2, 4)),
            "crazy(3,3)": _graph_T(crazy_graph(3, 3)),
            "square(3,3)": _graph_T(square_lattice(3, 3)),
            "hexagonal(3,3)": _graph_T(hexagonal_lattice(3, 3)),
            "surface d=3": _surface_T(3)}


def large_codes():
    from spf_graphs import crazy_graph, square_lattice, triangular_lattice, hexagonal_lattice
    return {"crazy(4,6)": _graph_T(crazy_graph(4, 6)),
            "square(5,5)": _graph_T(square_lattice(5, 5)),
            "triangular(5,5)": _graph_T(triangular_lattice(5, 5)),
            "hexagonal(5,5)": _graph_T(hexagonal_lattice(5, 5)),
            "surface d=5": _surface_T(5),
            "surface d=7": _surface_T(7)}


def _slug(s):
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in s)


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


# --------------------------------------------------------------------------
# small codes: exact over every loss pattern, full table
# --------------------------------------------------------------------------
def _small_policy(tab, label):
    from gcd.unheralded import core as U
    from gcd.unheralded import rollout as VR
    if label == "min-support":
        return U.MinSupportPolicy(tab)
    if label == "lookahead":
        return U.LookaheadPolicy(tab, top_actions=10, exact_below=64, rng=0,
                                 trust_output=False)
    k, name = label.split("-", 1)
    nostop = name.endswith("-nostop")
    name = name.replace("-nostop", "")
    inner = name.endswith("-best")
    name = name.replace("-best", "")
    kind, kw = {v[0]: (v[1], v[2]) for v in VALUES}[name]
    if inner:
        kw = dict(kw, inner="best")
    P = VR.RolloutValuePolicy(tab, k=int(k[1]), value=kind, **kw)
    if nostop:
        P.stop = None
    return P


def small_labels():
    labels = [f"k{k}-{v[0]}" for k in (1, 2) for v in VALUES]
    labels += [f"k2-{v}-best" for v in ("short", "cov", "lp", "lpx")]
    return labels + ["k1-short-nostop", "k2-lin0.5-nostop", "min-support", "lookahead"]


def small_job(code, p, label):
    from gcd.unheralded import core as U
    T = small_codes()[code]
    n = T.shape[1] // 2
    target = n - 1
    tab = U.OperatorTable.enumerate_all(T, G, target_qubit=target)
    t0 = time.perf_counter()
    if label == "optimum":
        v, _ = U.exact_optimum(tab, p, trust_output=False, exact_done=True)
        return {"code": code, "n": n, "p": p, "policy": label, "success": v,
                "table": len(tab), "seconds": time.perf_counter() - t0}
    others = [q for q in range(n) if q != target]
    if label == "heralded":
        tot = 0.0
        for bits in itertools.product([0, 1], repeat=len(others)):
            L = np.zeros(n, bool)
            L[others] = np.array(bits, bool)
            k = sum(bits)
            tot += U.heralded_success(tab, L, trust_output=False) * p ** k * (1 - p) ** (len(others) - k)
        return {"code": code, "n": n, "p": p, "policy": label, "success": tot,
                "table": len(tab), "seconds": time.perf_counter() - t0}
    P = _small_policy(tab, label)
    tot = steps = 0.0
    for bits in itertools.product([0, 1], repeat=len(others)):
        L = np.zeros(n, bool)
        L[others] = np.array(bits, bool)
        k = sum(bits)
        w = p ** k * (1 - p) ** (len(others) - k)
        r = U.run_trial(tab, P, L, p, trust_output=False)
        tot += w * r["success"]
        steps += w * r["steps"]
    return {"code": code, "n": n, "p": p, "policy": label, "success": tot,
            "mean_steps": steps, "table": len(tab),
            "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------
# large codes: replenished pools, shared loss draws
# --------------------------------------------------------------------------
def _pool_path(code, g):
    return OUT / "pools" / f"{_slug(code)}_g{g}.npz"


def prep_pool(code, g):
    from gcd.unheralded import core as U
    from gcd.sampling.canteaut_chabaud import build_pool_cc
    T = large_codes()[code]
    with contextlib.redirect_stdout(io.StringIO()):
        pool = build_pool_cc(T, g, target_qubit=None, iters=POOL_ITERS, rng=0)
    tab = U.OperatorTable.from_pool(pool, G, None, limit=POOL_LIMIT)
    path = _pool_path(code, g)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, xs=tab.xs, zs=tab.zs)
    return {"code": code, "g": g, "operators": len(tab),
            "lightest": int(tab.weights.min())}


def _draws(code, p):
    from gcd.unheralded import core as U
    n = large_codes()[code].shape[1] // 2
    seed = 1000 * sorted(large_codes()).index(code) + int(round(100 * p))
    return U.sample_losses(n, p, TRIALS, target_qubit=None, rng=seed)


def heralded_job(code, p):
    from gcd.unheralded import core as U
    T = large_codes()[code]
    t0 = time.perf_counter()
    ok = [int(U.heralded_ilp(T, l, G, target_qubit=None, trust_output=False))
          for l in _draws(code, p)]
    return {"code": code, "p": p, "policy": "heralded", "ok": ok,
            "success": float(np.mean(ok)), "seconds": time.perf_counter() - t0}


def _load_table(code, g):
    from gcd.unheralded import core as U
    d = np.load(_pool_path(code, g))
    n = large_codes()[code].shape[1] // 2
    return U.OperatorTable(d["xs"], d["zs"], n, G, None)


def _large_policy(tab, T, label):
    from gcd.unheralded import core as U
    from gcd.unheralded import rollout as VR
    kw = dict(tableau=T, g=G, top_actions=10, rng=0, trust_output=False)
    if label == "min-support":
        return VR.Replenished(U.MinSupportPolicy(tab), T, g=G, rng=0)
    if label == "lookahead":
        return VR.Replenished(U.LookaheadPolicy(tab, samples=256, cap=128, top_actions=10,
                                                rng=0, trust_output=False), T, g=G, rng=0)
    gexp = label.startswith("gexp-")
    k, name = label.replace("gexp-", "").split("-", 1)
    if name.endswith("-best"):                  # k=2 with the best inner action
        name = name[:-len("-best")]
        kw.update(inner="best", inner_top=10)
    kind, vkw = {v[0]: (v[1], v[2]) for v in VALUES}[name]
    if gexp:
        return VR.GExpandPolicy(tab, k=int(k[1]), value=kind, **vkw, **kw)
    return VR.RolloutValuePolicy(tab, k=int(k[1]), value=kind, **vkw, **kw)


def large_labels():
    return [f"k{k}-{v[0]}" for k in (1, 2) for v in VALUES] + ["min-support", "lookahead"]


def large_job(code, p, label):
    from gcd.unheralded import core as U
    T = large_codes()[code]
    base = _load_table(code, 1 if label.startswith("gexp-") else 3)
    ok, steps, added, raises, finals = [], 0, 0, [], []
    t0 = time.perf_counter()
    for l in _draws(code, p):
        tab = base.copy()                       # searches extend the table
        P = _large_policy(tab, T, label)
        P.reset()
        with contextlib.redirect_stdout(io.StringIO()):
            r = U.run_trial(tab, P, l, p, trust_output=False)
        ok.append(int(r["success"]))
        steps += r["steps"]
        added += getattr(P, "added", 0)
        if label.startswith("gexp-"):
            raises.append(P.raises)
            finals.append(P.g_cur)
    dt = time.perf_counter() - t0
    out = {"code": code, "p": p, "policy": label, "ok": ok,
           "success": float(np.mean(ok)), "ms_per_decision": 1e3 * dt / max(steps, 1),
           "seconds": dt, "added_per_trial": added / len(ok)}
    if raises:
        out["raises"] = raises
        out["final_g"] = finals
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run(jobs, workers=WORKERS):
    """jobs: list of (path, function, args). Skips finished ones."""
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futs = {ex.submit(f, *a): path for path, f, a in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            path = futs[fu]
            try:
                res = fu.result()
            except Exception as e:                # record and carry on
                print(f"[{i}/{len(todo)}] FAILED {path.name}: {e!r}", flush=True)
                continue
            _write(path, res)
            what = (f"success {res['success']:.4f}" if "success" in res
                    else f"{res.get('operators')} operators")
            print(f"[{i}/{len(todo)}] {path.name}: {what}"
                  f" ({res.get('seconds', 0):.0f}s)", flush=True)


def main(argv):
    phase = argv[1] if len(argv) > 1 else ""
    if phase == "prep":
        jobs = [(OUT / "pools" / f"{_slug(c)}_g{g}.json", prep_pool, (c, g))
                for c in large_codes() for g in (G, 1)]
        run(jobs)
        jobs = [(OUT / "large" / f"{_slug(c)}_p{p}_heralded.json", heralded_job, (c, p))
                for c in large_codes() for p in PS]
        run(jobs)
    elif phase == "small":
        jobs = [(OUT / "small" / f"{_slug(c)}_p{p}_{_slug(lab)}.json", small_job, (c, p, lab))
                for c in small_codes() for p in PS
                for lab in ["optimum", "heralded"] + small_labels()]
        run(jobs)
    elif phase == "large":
        jobs = [(OUT / "large" / f"{_slug(c)}_p{p}_{_slug(lab)}.json", large_job, (c, p, lab))
                for p in PS for c in large_codes() for lab in large_labels()]
        run(jobs)
    elif phase == "labels":                     # chosen policies on the large codes
        jobs = [(OUT / "large" / f"{_slug(c)}_p{p}_{_slug(lab)}.json", large_job, (c, p, lab))
                for p in PS for c in large_codes() for lab in argv[2:]]
        run(jobs)
    elif phase == "gexp":
        labels = [f"gexp-k{k}-{v}" for v in argv[2:4] for k in (1, 2)]
        jobs = [(OUT / "large" / f"{_slug(c)}_p{p}_{_slug(lab)}.json", large_job, (c, p, lab))
                for p in PS for c in large_codes() for lab in labels]
        run(jobs)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
