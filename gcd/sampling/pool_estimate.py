"""Batch estimation of shortest-logical lengths over many loss patterns.

Solving a threshold sweep one loss pattern at a time wastes almost all the work,
because a single logical operator is reusable across patterns. If (x, z) is a
valid g-SPF pair for the unreduced code with joint support U, then conditions C1
(right logical coset) and C4 (the g-SPF anticommutation condition) do not mention
the loss set at all, and C2 (no support on lost qubits) is exactly the statement
that U is disjoint from it. So

    (x, z) is feasible for loss list L   <=>   U n L = empty,

and |U| is then an upper bound on the shortest logical for L.

The method
----------
1. Build a *pool* once: run information-set decoding on the unreduced code and
   keep every accepted candidate, not just the best. Store each one's support.
2. Answer each loss list with a set-disjointness query against the pool, taking
   the lightest operator that avoids it. No linear algebra per list.
3. When no pool member avoids a list, fall back to a real ISD solve for that
   list -- and harvest every operator that solve accepted back into the pool, so
   the pool learns the high-loss regions as the batch proceeds.

Measured on BB(6,6) (n=72), 200 loss lists, a 10s pool of ~7900 operators:
answers 200/200 lists at p=0.05 and 198/200 at p=0.10 in ~40ms total, against
~190s for 200 independent ISD runs. At p=0.05 the pool's answers are *shorter*
than a 1s-per-list ISD run (ratio 0.94), because ten seconds of global search
shared across every list beats one second spent on each.

Where it breaks
---------------
Hit rate falls as loss rises (100% / 99% / 83% at p = 0.05 / 0.10 / 0.15).
Conditioning on a large loss set genuinely changes the problem: the optimum over
the surviving code can be an operator that is nowhere near globally short, so no
pool member resembles it. That is what the fallback is for.

Every number this module returns is an **upper bound**. Use `calibrate` to
measure the bias against exact solves on a subsample.

Prior measurements must be identical across the batch (C3 depends on them), and
are passed once to `build_pool`.
"""

import time
from dataclasses import dataclass, field

import numpy as np

import tableau as ta
import stabiliser_code as sc
from generalised_spf import generalised_spf_logical
from gcd.sampling.isd import (commuting_generators, reduce_problem, reduce_vector,
                 repair_pair, rref_gf2, shorten_pair, support_and_anti,
                 violation)


# --------------------------------------------------------------------------
# Loss sampling
# --------------------------------------------------------------------------
def nested_loss_masks(num_qubits, probs, num_shots, exclude=None, rng=None):
    """Loss masks for several loss rates, nested by construction.

    Draws one uniform per (shot, qubit) and thresholds it at each probability, so
    L(p1) is a subset of L(p2) whenever p1 <= p2. Two things follow:

    * the shortest logical is monotone along the sweep, since a larger loss set
      is strictly more constrained -- `estimate_sweep` enforces this;
    * any operator feasible at a high loss rate is feasible at every lower one,
      so a single pool serves the whole sweep.

    It is also the standard common-random-numbers variance reduction for the
    threshold estimate itself, independent of anything else here.

    Returns {p: (num_shots, num_qubits) bool array}.
    """
    rng = np.random.default_rng(rng)
    u = rng.random((num_shots, num_qubits))
    out = {}
    for p in probs:
        mask = u < p
        if exclude is not None:
            mask[:, exclude] = False
        out[float(p)] = mask
    return out


# --------------------------------------------------------------------------
# The pool
# --------------------------------------------------------------------------
@dataclass
class Pool:
    """Short logical operators, kept weight-ascending, keyed by their support.

    The operators themselves are stored alongside their supports, so an estimate
    can always be turned back into an actual logical pair and verified. That
    costs 4n bits each -- a few megabytes for a pool of thousands.

    Additions accumulate in Python lists and are materialised into arrays on the
    first `sort`/`query`, so building a large pool stays linear rather than
    re-allocating on every insert.
    """
    n: int
    supports: np.ndarray = field(default=None)   # (K, n) bool, weight-sorted
    weights: np.ndarray = field(default=None)    # (K,) int
    xs: np.ndarray = field(default=None)         # (K, 2n) uint8
    zs: np.ndarray = field(default=None)         # (K, 2n) uint8
    _pending: list = field(default_factory=list, repr=False)
    _seen: set = field(default_factory=set, repr=False)

    def __post_init__(self):
        if self.supports is None:
            self.supports = np.zeros((0, self.n), dtype=bool)
            self.weights = np.zeros(0, dtype=np.int64)
            self.xs = np.zeros((0, 2 * self.n), dtype=np.uint8)
            self.zs = np.zeros((0, 2 * self.n), dtype=np.uint8)

    def __len__(self):
        return int(self.supports.shape[0]) + len(self._pending)

    def add_pair(self, x, z):
        """Add one logical pair. Returns True if its support was new."""
        x = np.asarray(x, dtype=np.uint8).ravel()
        z = np.asarray(z, dtype=np.uint8).ravel()
        n = self.n
        mask = (x[:n] | x[n:] | z[:n] | z[n:]).astype(bool)
        key = mask.tobytes()
        if key in self._seen:
            return False
        self._seen.add(key)
        self._pending.append((mask, x.copy(), z.copy()))
        return True

    def _flush(self):
        if not self._pending:
            return
        masks, xs, zs = zip(*self._pending)
        self.supports = np.vstack([self.supports, np.asarray(masks, dtype=bool)])
        self.xs = np.vstack([self.xs, np.asarray(xs, dtype=np.uint8)])
        self.zs = np.vstack([self.zs, np.asarray(zs, dtype=np.uint8)])
        self.weights = np.concatenate(
            [self.weights, np.asarray([int(m.sum()) for m in masks], dtype=np.int64)])
        self._pending.clear()

    def sort(self):
        self._flush()
        order = np.argsort(self.weights, kind="stable")
        self.supports = self.supports[order]
        self.weights = self.weights[order]
        self.xs = self.xs[order]
        self.zs = self.zs[order]
        return self

    def operator(self, index):
        """The (x, z) pair behind a query result."""
        self._flush()
        return self.xs[index].copy(), self.zs[index].copy()

    def query(self, loss_masks, block=512):
        """Lightest pool operator avoiding each loss list.

        loss_masks : (N, n) bool. Returns (estimates, index) where estimates[i]
        is the weight of the lightest operator disjoint from list i and index[i]
        locates it in the pool, both -1 when the pool has none.

        The pool is weight-sorted and scanned in blocks, dropping lists as soon
        as they are answered -- most are settled by the lightest few hundred
        operators, so later blocks touch very few columns.
        """
        self._flush()
        L = np.ascontiguousarray(np.asarray(loss_masks, dtype=bool))
        if L.ndim == 1:
            L = L[None, :]
        N = L.shape[0]
        est = np.full(N, -1, dtype=np.int64)
        which = np.full(N, -1, dtype=np.int64)
        if self.supports.shape[0] == 0:
            return est, which

        pending = np.arange(N)
        Lu = L.astype(np.uint8)
        for start in range(0, self.supports.shape[0], block):
            if pending.size == 0:
                break
            P = self.supports[start:start + block].astype(np.uint8)
            free = (P @ Lu[pending].T) == 0        # (b, |pending|)
            got = free.any(axis=0)
            if got.any():
                idx = np.argmax(free[:, got], axis=0) + start
                est[pending[got]] = self.weights[idx]
                which[pending[got]] = idx
                pending = pending[~got]
        return est, which


def _harvest_loop(rows, x_seed, z_seed, g, target=None, budget=1.0, iters=None,
                  rng=None, pool=None, indices=None, n_full=None, sink=None):
    """ISD loop that records every accepted candidate rather than only the best.

    When `indices`/`n_full` are given the candidates are lifted back to full
    width before being stored, so operators found on a reduced problem are
    reusable for other loss lists.
    """
    rng = np.random.default_rng(rng)
    two_m = rows.shape[1]
    m = two_m // 2
    t0 = time.perf_counter()
    best = None
    tried = accepted = 0

    while True:
        if iters is not None:
            if tried >= iters:
                break
        elif time.perf_counter() - t0 > budget:
            break
        tried += 1

        perm = rng.permutation(m)
        if target is not None:
            perm = np.concatenate([perm[perm != target], [target]])
        order = np.empty(two_m, dtype=int)
        order[0::2] = perm
        order[1::2] = perm + m

        R, piv = rref_gf2(rows[:, order])
        x = np.empty(two_m, dtype=np.uint8); x[order] = reduce_vector(x_seed[order], R, piv)
        z = np.empty(two_m, dtype=np.uint8); z[order] = reduce_vector(z_seed[order], R, piv)

        _, a_n, a_m = support_and_anti(x, z, m)
        if violation(a_n, a_m, g, target)[0] != 0:
            x, z, ok = repair_pair(rows, x, z, g, target)
            if not ok:
                continue
        x, z = shorten_pair(rows, x, z, g, target)
        accepted += 1

        s = int(support_and_anti(x, z, m)[0][0])
        if best is None or s < best[0]:
            best = (s, x.copy(), z.copy())

        if pool is not None:
            if indices is None:
                pool.add_pair(x, z)
            else:
                pool.add_pair(sc.restore_lost_qubits(x, indices, n_full),
                              sc.restore_lost_qubits(z, indices, n_full))
        if sink is not None:
            sink.append((s, x.copy(), z.copy()))

    return best, tried, accepted, time.perf_counter() - t0


def build_pool(tableau, g, target_qubit=None, measurements=(), budget=10.0,
               iters=None, rng=None, logical_qubit=0):
    """Collect short logical operators for the unreduced code.

    Cost is independent of how many loss lists you intend to answer.
    """
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    measurements = [np.asarray(mm, dtype=np.uint8).ravel() for mm in measurements]

    red = reduce_problem(T, [], logical_qubit=logical_qubit)
    if red is None:
        raise ValueError("no clean logical for the unreduced code")
    T_red, x0, z0, indices = red

    if measurements:
        seed, _, _ = generalised_spf_logical(
            T, [mm.tolist() for mm in measurements], [], g,
            target_qubit=target_qubit, minimise_support=False,
            logical_qubit=logical_qubit)
        if not seed["success"]:
            raise ValueError("no feasible seed under the given measurements")
        x0 = np.asarray(seed["x"], dtype=np.uint8).ravel()
        z0 = np.asarray(seed["z"], dtype=np.uint8).ravel()
        rows = commuting_generators(T_red, measurements)
    else:
        rows = T_red

    pool = Pool(n=n)
    _, tried, accepted, elapsed = _harvest_loop(
        rows, x0, z0, g, target=target_qubit, budget=budget, iters=iters,
        rng=rng, pool=pool)
    pool.sort()
    pool.build_stats = {"iters": tried, "accepted": accepted, "elapsed": elapsed}
    return pool


# --------------------------------------------------------------------------
# Batch estimation
# --------------------------------------------------------------------------
def estimate_batch(tableau, loss_masks, g, pool=None, target_qubit=None,
                   measurements=(), pool_budget=10.0, fallback=True,
                   fallback_budget=1.0, harvest=True, rng=None,
                   logical_qubit=0, verbose=False):
    """Upper-bound the shortest logical for every loss list in a batch.

    loss_masks : (N, n) boolean array, one row per loss list.

    Returns a dict with `estimates` (-1 where nothing was found), `source`
    (\"pool\" / \"isd\" / \"none\"), the pool, and counts/timings.
    """
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    L = np.asarray(loss_masks, dtype=bool)
    if L.ndim == 1:
        L = L[None, :]
    assert L.shape[1] == n, f"loss masks must have {n} columns, got {L.shape[1]}"

    t_start = time.perf_counter()
    t_pool = 0.0
    if pool is None:
        t0 = time.perf_counter()
        pool = build_pool(T, g, target_qubit=target_qubit,
                          measurements=measurements, budget=pool_budget,
                          rng=rng, logical_qubit=logical_qubit)
        t_pool = time.perf_counter() - t0
        if verbose:
            print(f"pool: {len(pool)} operators in {t_pool:.1f}s")

    t0 = time.perf_counter()
    est, which = pool.query(L)
    t_query = time.perf_counter() - t0
    hit = est >= 0
    source = np.where(hit, "pool", "none").astype(object)
    operators = [None] * L.shape[0]
    for i in np.flatnonzero(hit):
        operators[i] = pool.operator(int(which[i]))

    n_fallback = n_infeasible = 0
    t_fallback = 0.0
    if fallback and (~hit).any():
        rng_fb = np.random.default_rng(rng)
        t0 = time.perf_counter()
        for i in np.flatnonzero(~hit):
            lost = np.flatnonzero(L[i]).tolist()
            red = reduce_problem(T, lost, logical_qubit=logical_qubit)
            if red is None:
                n_infeasible += 1
                continue
            T_red, xr, zr, indices = red
            tgt = None
            if target_qubit is not None:
                if target_qubit not in indices:
                    n_infeasible += 1
                    continue
                tgt = int(np.where(indices == target_qubit)[0][0])
            rows = T_red
            if measurements:
                keep = np.concatenate([indices, indices + n])
                seed, _, _ = generalised_spf_logical(
                    T, [list(mm) for mm in measurements], lost, g,
                    target_qubit=target_qubit, minimise_support=False,
                    logical_qubit=logical_qubit)
                if not seed["success"]:
                    n_infeasible += 1
                    continue
                xr = np.asarray(seed["x"], dtype=np.uint8).ravel()[keep]
                zr = np.asarray(seed["z"], dtype=np.uint8).ravel()[keep]
                rows = commuting_generators(
                    T_red, [np.asarray(mm, dtype=np.uint8).ravel()[keep]
                            for mm in measurements])
            best, _, _, _ = _harvest_loop(
                rows, xr, zr, g, target=tgt, budget=fallback_budget,
                rng=rng_fb, pool=pool if harvest else None,
                indices=indices, n_full=n)
            n_fallback += 1
            if best is None:
                n_infeasible += 1
                continue
            est[i] = best[0]
            source[i] = "isd"
            operators[i] = (np.asarray(sc.restore_lost_qubits(best[1], indices, n)).ravel(),
                            np.asarray(sc.restore_lost_qubits(best[2], indices, n)).ravel())
        if harvest:
            pool.sort()
        t_fallback = time.perf_counter() - t0

    return {"estimates": est, "source": source, "hit": hit, "pool": pool,
            "operators": operators,
            "n_pool_hits": int(hit.sum()), "n_fallback": n_fallback,
            "n_infeasible": n_infeasible, "pool_size": len(pool),
            "t_pool": t_pool, "t_query": t_query, "t_fallback": t_fallback,
            "t_total": time.perf_counter() - t_start}


def estimate_sweep(tableau, probs, num_shots, g, target_qubit=None,
                   measurements=(), pool_budget=10.0, fallback=True,
                   fallback_budget=1.0, rng=None, logical_qubit=0,
                   monotone=True, verbose=False):
    """Estimate over a whole loss-probability sweep using nested loss sets.

    Processes the sweep from the highest loss rate down, so the pool is enriched
    where it is weakest first and every operator harvested there is reusable at
    every lower rate. With `monotone`, a per-shot running minimum is applied as
    the loss rate falls, which is valid because the loss sets are nested: an
    operator avoiding L(p_high) also avoids L(p_low).

    Returns {p: {...}} plus the shared pool.
    """
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    probs = sorted(float(p) for p in probs)
    masks = nested_loss_masks(n, probs, num_shots, exclude=target_qubit, rng=rng)

    pool = build_pool(T, g, target_qubit=target_qubit, measurements=measurements,
                      budget=pool_budget, rng=rng, logical_qubit=logical_qubit)
    if verbose:
        print(f"pool: {len(pool)} operators "
              f"({pool.build_stats['elapsed']:.1f}s, "
              f"{pool.build_stats['accepted']}/{pool.build_stats['iters']} accepted)")

    out = {}
    running = None
    for p in sorted(probs, reverse=True):
        res = estimate_batch(T, masks[p], g, pool=pool, target_qubit=target_qubit,
                             measurements=measurements, fallback=fallback,
                             fallback_budget=fallback_budget, rng=rng,
                             logical_qubit=logical_qubit)
        est = res["estimates"].astype(float)
        est[est < 0] = np.nan
        if monotone:
            running = est if running is None else np.fmin(running, est)
            est = running.copy()
        res["estimates_monotone"] = est
        res["loss_masks"] = masks[p]
        out[p] = res
        if verbose:
            ok = np.isfinite(est)
            print(f" p={p:<5} pool hits {res['n_pool_hits']:4d}/{num_shots}  "
                  f"fallbacks {res['n_fallback']:3d}  "
                  f"unsolved {int((~ok).sum()):3d}  "
                  f"mean support {np.nanmean(est):5.2f}  "
                  f"{res['t_total']:5.1f}s")
    return {"by_prob": out, "pool": pool, "masks": masks}


# --------------------------------------------------------------------------
# Calibration: how biased is the upper bound?
# --------------------------------------------------------------------------
def calibrate(tableau, loss_masks, estimates, g, target_qubit=None,
              measurements=(), sample=10, max_time=60.0, rng=None,
              logical_qubit=0):
    """Compare the batch estimates against exact solves on a random subsample.

    Only trials where CP-SAT proved optimality are counted -- comparing against a
    censored incumbent would flatter the estimate. Returns the mean ratio, the
    number of exact agreements, and the raw rows.
    """
    T = ta.to_gf2_tableau(tableau)
    L = np.asarray(loss_masks, dtype=bool)
    est = np.asarray(estimates)
    rng = np.random.default_rng(rng)

    usable = np.flatnonzero(est > 0)
    if usable.size == 0:
        return {"n": 0, "mean_ratio": float("nan"), "exact": 0, "rows": []}
    k = min(sample, usable.size)
    pick = rng.choice(usable, size=k, replace=False)

    rows = []
    for i in pick:
        lost = np.flatnonzero(L[i]).tolist()
        r, _, _ = generalised_spf_logical(
            T, [list(mm) for mm in measurements], lost, g,
            target_qubit=target_qubit, minimise_support=True, max_time=max_time,
            logical_qubit=logical_qubit)
        if not r["success"]:
            continue
        truth = sc.pair_support(r["x"], r["z"], target_qubit, size=True) or 0
        rows.append({"index": int(i), "estimate": int(est[i]), "exact": int(truth),
                     "proved": r["status_name"] == "OPTIMAL",
                     "bound": r["bound"], "status": r["status_name"]})
    proved = [r for r in rows if r["proved"]]
    if not proved:
        return {"n": 0, "mean_ratio": float("nan"), "exact": 0, "rows": rows}
    ratios = [r["estimate"] / r["exact"] for r in proved]
    return {"n": len(proved), "mean_ratio": float(np.mean(ratios)),
            "worst_ratio": float(np.max(ratios)),
            "exact": sum(r["estimate"] == r["exact"] for r in proved),
            "rows": rows}


if __name__ == "__main__":
    from code_importer import bb_tableau, rotated_surface_code

    # the sweep, on a code where exact minimisation is impractical
    T = ta.to_gf2_tableau(bb_tableau((6, 6))[2])
    print(f"BB(6,6), n={T.shape[1] // 2} -- 600 loss lists over three rates\n")
    out = estimate_sweep(T, [0.05, 0.10, 0.15], num_shots=200, g=3,
                         pool_budget=5.0, fallback_budget=0.5, rng=0,
                         verbose=True)
    total = sum(r["t_total"] for r in out["by_prob"].values())
    print(f"  total {total:.1f}s for 600 lists "
          f"(~{600 * 0.95:.0f}s as independent ISD runs)")

    # calibration, on a code where CP-SAT actually proves optimality
    Ts = ta.to_gf2_tableau(rotated_surface_code(7)[2])
    ns = Ts.shape[1] // 2
    masks = nested_loss_masks(ns, [0.10], 60, rng=1)[0.10]
    res = estimate_batch(Ts, masks, 3, pool_budget=2.0, fallback_budget=0.5, rng=0)
    cal = calibrate(Ts, masks, res["estimates"], 3, sample=15, max_time=30, rng=0)
    print(f"\nsurface d=7 (n={ns}): pool {res['pool_size']} operators, "
          f"{res['n_pool_hits']}/60 answered from the pool in "
          f"{res['t_query'] * 1e3:.1f}ms")
    print(f"  calibration vs proved optima: mean {cal['mean_ratio']:.3f}x, "
          f"exact {cal['exact']}/{cal['n']}")
