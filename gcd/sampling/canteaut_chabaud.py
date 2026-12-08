"""Canteaut-Chabaud information-set decoding for short g-SPF logical operators.

`isd` draws a fresh random permutation every iteration and pays a full Gaussian
elimination for it. Profiling that loop at n=72 puts `rref_gf2` at 0.995 s of a
2.0 s search -- half the time goes into rebuilding a reduction from scratch,
when consecutive information sets could have shared almost all of their work.

Canteaut-Chabaud replaces the rebuild with an *update*. Keep the reduced
generator matrix and its pivot columns; to move to a neighbouring information
set, swap one column out and one column in and eliminate the new pivot from the
other rows. That is a single pass, O(R * 2m), against O(R^2 * 2m) for the
elimination it replaces.

    M[i, piv[i]] = 1 and M[k, piv[i]] = 0 for k != i

is the invariant `reduce_vector` needs, and the swap preserves it: the incoming
column c is cleared from every row but i, and no *other* pivot column is
disturbed, because M[i] is zero on all of them. The outgoing column keeps its 1
in row i and acquires 1s elsewhere, which is exactly what makes it an ordinary
non-pivot column again.

The trade
---------
Prange's iterations are statistically independent, which is why it has no
local-minimum failure mode -- the write-up leans on this. A single column swap
changes the information set by one element out of R, so consecutive
Canteaut-Chabaud samples are strongly correlated: cheaper samples, but each one
tells you less. `swaps` controls where you sit on that curve (1 is pure
Canteaut-Chabaud, large values approach a fresh set), and `restart` rebuilds
from a random permutation periodically so the walk cannot get trapped.

Whether the throughput pays for the correlation is an empirical question, and
the measured answer differs sharply between the two settings.

Single instance -- not worth it
-------------------------------
BB(6,6), n=72, g=3, 15 loss patterns, 1 s budget each:

    method            it/s   mean support   vs Prange   W/T/L
    Prange (isd)      2407      19.27         1.000     -
    cc swaps=1        6101      19.80         1.028     1/9/5
    cc swaps=4        5170      19.27         1.000     1/13/1
    cc swaps=16       3593      19.00         0.986     3/11/1

Pure Canteaut-Chabaud is 2.5x the samples and *worse* answers. Decorrelating
with swaps=16 recovers a 1.4% edge, but by then the throughput advantage is down
to 1.5x and 3 wins against 1 loss in 15 trials is noise. The search was never
sample-starved -- more correlated draws are not more lottery tickets -- so
`isd.isd_shortest_logical` remains the recommendation for one loss list.

Pool building -- a clear win
----------------------------
`pool_estimate` answers many loss lists from one pool of globally short
operators, and its documented weakness is coverage at high loss. Here what
matters is *distinct* operators per second, and that is where the swap loop
pays. BB(6,6), 10 s pool budget, 500 loss lists per rate, shared masks:

    pool            operators   duplicate rate
    Prange               8272         0.1%
    cc swaps=1          15471        55.8%
    cc swaps=4          26768        10.6%
    cc swaps=8          24713         1.7%

    coverage      p=0.10          p=0.15            p=0.20
    Prange         98.6%           87.6%             56.4%
    cc swaps=4     99.4% (+6/-2)   91.0% (+26/-9)    66.8% (+65/-13)

(parentheses are paired list-by-list wins and losses against the Prange pool.)

The mechanism is the duplicate rate, not the raw speed. `Pool` keys operators by
their support, so a correlated sample that lands on a support already held is
discarded: at swaps=1, 56% of accepted candidates are thrown away as duplicates,
which is why it harvests fewer operators than its iteration count suggests.
swaps=4 keeps most of the speed while dropping duplication to 11%, and that
combination -- not throughput alone -- is what yields 3.2x the pool and the
coverage gain, which grows with loss rate exactly where the pool method needed
help. Estimate quality on lists both pools answer is a wash (114 shorter, 90
longer at p=0.15).

`build_pool_cc` returns a `pool_estimate.Pool`, so `query`, `estimate_batch` and
`calibrate` all take it unchanged.
"""

import time

import numpy as np

import tableau as ta
import stabiliser_code as sc
from generalised_spf import generalised_spf_logical
from gcd.sampling.isd import (commuting_generators, reduce_problem, reduce_vector,
                 repair_pair, rref_gf2, shorten_pair, support_and_anti,
                 violation)
from gcd.sampling.pool_estimate import Pool


class CCState:
    """A reduced generator matrix that moves between information sets by swaps.

    `M` is kept in original column indexing (not permuted), so `piv` holds real
    column indices and `reduce_vector(v, M, piv)` applies directly.
    """

    def __init__(self, rows, m, target=None, rng=None, tries=8):
        self.rows = np.ascontiguousarray(rows, dtype=np.uint8)
        self.m = m
        self.two_m = 2 * m
        self.rng = np.random.default_rng(rng)
        self.tries = tries
        self.target = target

        # the target qubit must keep its support, so its two columns are barred
        # from ever becoming pivots -- the incremental analogue of `isd`
        # placing the target last in the permutation
        self.forbid = np.zeros(self.two_m, dtype=bool)
        if target is not None:
            self.forbid[target] = True
            self.forbid[target + m] = True

        self.swaps_done = 0
        self.rebuilds = 0
        self.rebuild()

    def rebuild(self):
        """Fresh information set from a random permutation (a Prange draw)."""
        perm = self.rng.permutation(self.m)
        if self.target is not None:
            perm = np.concatenate([perm[perm != self.target], [self.target]])
        order = np.empty(self.two_m, dtype=int)
        order[0::2] = perm
        order[1::2] = perm + self.m

        Mp, pivp = rref_gf2(self.rows[:, order])
        M = np.zeros((Mp.shape[0], self.two_m), dtype=np.uint8)
        M[:, order] = Mp                       # back to original indexing
        self.M = M
        self.piv = np.asarray(order)[pivp].astype(int)
        self.is_piv = np.zeros(self.two_m, dtype=bool)
        self.is_piv[self.piv] = True
        self.rebuilds += 1
        return self

    def swap(self):
        """Move one column into the information set and one out. O(R * 2m)."""
        r = self.M.shape[0]
        if r == 0:
            return False
        for _ in range(self.tries):
            i = int(self.rng.integers(r))
            row = self.M[i]
            # a column can take over row i's pivot only where that row is 1
            cand = np.flatnonzero((row != 0) & ~self.is_piv & ~self.forbid)
            if cand.size == 0:
                continue
            c = int(cand[self.rng.integers(cand.size)])

            hit = np.flatnonzero(self.M[:, c])
            hit = hit[hit != i]
            if hit.size:
                self.M[hit] ^= row             # row is M[i]; i is not in hit

            self.is_piv[self.piv[i]] = False
            self.is_piv[c] = True
            self.piv[i] = c
            self.swaps_done += 1
            return True
        return False

    def reduce(self, v):
        """Coset representative vanishing on the current information set."""
        return reduce_vector(v, self.M, self.piv)


def _cc_loop(rows, x_seed, z_seed, g, target=None, budget=1.0, iters=None,
             stall=None, swaps=1, restart=None, repair=True, polish=True,
             rng=None, pool=None, indices=None, n_full=None, sink=None):
    """Shared Canteaut-Chabaud loop.

    Drives both the single-instance search and the pool harvest; `pool`/`sink`
    turn it from "keep the best" into "keep everything", which is what the batch
    setting needs.
    """
    two_m = rows.shape[1]
    m = two_m // 2
    state = CCState(rows, m, target=target, rng=rng)
    t0 = time.perf_counter()

    best = None
    tried = accepted = repaired = since_gain = 0
    first = True
    while True:
        if iters is not None:
            if tried >= iters:
                break
        elif time.perf_counter() - t0 > budget:
            break
        if stall is not None and since_gain >= stall:
            break

        if not first:
            if restart is not None and tried % restart == 0:
                state.rebuild()
            else:
                for _ in range(swaps):
                    if not state.swap():
                        state.rebuild()
                        break
        first = False
        tried += 1

        x = state.reduce(x_seed)
        z = state.reduce(z_seed)

        _, a_n, a_m = support_and_anti(x, z, m)
        ok = violation(a_n, a_m, g, target)[0] == 0
        if not ok and repair:
            x, z, ok = repair_pair(rows, x, z, g, target)
            if ok:
                repaired += 1
        if not ok:
            continue

        accepted += 1
        if polish:
            x, z = shorten_pair(rows, x, z, g, target)
        s = int(support_and_anti(x, z, m)[0][0])
        if best is None or s < best[0]:
            best = (s, x.copy(), z.copy())
            since_gain = 0
        else:
            since_gain += 1

        if pool is not None:
            if indices is None:
                pool.add_pair(x, z)
            else:
                pool.add_pair(sc.restore_lost_qubits(x, indices, n_full),
                              sc.restore_lost_qubits(z, indices, n_full))
        if sink is not None:
            sink.append((s, x.copy(), z.copy()))

    return {"best": best, "iters": tried, "accepted": accepted,
            "repaired": repaired, "swaps": state.swaps_done,
            "rebuilds": state.rebuilds,
            "acceptance": accepted / tried if tried else 0.0,
            "stalled": stall is not None and since_gain >= stall,
            "elapsed": time.perf_counter() - t0}


def cc_search(T_red, x_red, z_red, g, target=None, budget=1.0, iters=None,
              stall=None, swaps=4, restart=None, repair=True, polish=True,
              rng=None):
    """Canteaut-Chabaud analogue of `isd.isd_search`. Same return shape."""
    out = _cc_loop(T_red, x_red, z_red, g, target=target, budget=budget,
                   iters=iters, stall=stall, swaps=swaps, restart=restart,
                   repair=repair, polish=polish, rng=rng)
    best = out.pop("best")
    return {"support": None if best is None else best[0],
            "x": None if best is None else best[1],
            "z": None if best is None else best[2], **out}


def cc_shortest_logical(tableau, lost_qubits, g, target_qubit=None,
                        measurements=(), budget=1.0, iters=None, stall=None,
                        swaps=4, restart=None, repair=True, polish=True,
                        rng=None, logical_qubit=0):
    """Drop-in alternative to `isd.isd_shortest_logical`.

    Returns an **upper bound** on the shortest g-SPF support, in the same dict
    shape, with `swaps`/`rebuilds` added to the diagnostics.

    Provided for completeness and for the `swaps` sweep that produced the table
    above; on the measured instances it does not beat `isd_shortest_logical` for
    a single loss list, so prefer that one unless you have re-measured on your
    own codes. `swaps` defaults to 4, the smallest value that cost nothing in
    answer quality.
    """
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    measurements = [np.asarray(mm, dtype=np.uint8).ravel() for mm in measurements]

    red = reduce_problem(T, lost_qubits, logical_qubit=logical_qubit)
    if red is None:
        return {"success": False, "status_name": "no clean logical", "x": None,
                "z": None, "support_size": None, "early": True}
    T_red, x_red, z_red, indices = red
    keep = np.concatenate([indices, indices + n])

    target_reduced = None
    if target_qubit is not None:
        if target_qubit not in indices:
            return {"success": False, "status_name": "target lost", "x": None,
                    "z": None, "support_size": None, "early": True}
        target_reduced = int(np.where(indices == target_qubit)[0][0])

    if measurements:
        seed, early, _ = generalised_spf_logical(
            T, [mm.tolist() for mm in measurements], list(lost_qubits), g,
            target_qubit=target_qubit, minimise_support=False,
            logical_qubit=logical_qubit)
        if not seed["success"]:
            return {"success": False, "status_name": "no feasible seed", "x": None,
                    "z": None, "support_size": None, "early": bool(early)}
        x_red = np.asarray(seed["x"], dtype=np.uint8).ravel()[keep]
        z_red = np.asarray(seed["z"], dtype=np.uint8).ravel()[keep]
        rows = commuting_generators(T_red, [mm[keep] for mm in measurements])
    else:
        rows = T_red

    out = cc_search(rows, x_red, z_red, g, target=target_reduced, budget=budget,
                    iters=iters, stall=stall, swaps=swaps, restart=restart,
                    repair=repair, polish=polish, rng=rng)
    diag = {k: out[k] for k in ("iters", "accepted", "repaired", "acceptance",
                                "stalled", "elapsed", "swaps", "rebuilds")}
    if out["support"] is None:
        return {"success": False, "status_name": "no feasible pair found",
                "x": None, "z": None, "support_size": None, "early": False, **diag}

    x_full = np.asarray(sc.restore_lost_qubits(out["x"], indices, n)).ravel()
    z_full = np.asarray(sc.restore_lost_qubits(out["z"], indices, n)).ravel()
    return {"success": True, "status_name": "cc", "x": x_full, "z": z_full,
            "support_size": out["support"], "early": False, **diag}


# --------------------------------------------------------------------------
# Pool building: many loss lists from one harvest
# --------------------------------------------------------------------------
def build_pool_cc(tableau, g, target_qubit=None, measurements=(), budget=10.0,
                  iters=None, swaps=4, restart=None, rng=None, logical_qubit=0):
    """`pool_estimate.build_pool` with the Canteaut-Chabaud loop.

    The setting the swap loop is actually good for: 3.2x the operators of a
    Prange pool at equal budget, and coverage gains that grow with loss rate
    (+0.8, +3.4 and +10.4 points at p = 0.10, 0.15, 0.20 on BB(6,6)).

    `swaps` defaults to 4 because the binding constraint is duplicate supports,
    not elimination cost: swaps=1 is faster per sample but 56% of what it
    accepts collides with a support the pool already holds, so it ends up with
    little more than half the operators. See the module docstring.

    Returns a `pool_estimate.Pool`, usable anywhere `build_pool`'s is.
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
    out = _cc_loop(rows, x0, z0, g, target=target_qubit, budget=budget,
                   iters=iters, swaps=swaps, restart=restart, rng=rng, pool=pool)
    pool.sort()
    pool.build_stats = {"iters": out["iters"], "accepted": out["accepted"],
                        "swaps": out["swaps"], "rebuilds": out["rebuilds"],
                        "elapsed": out["elapsed"]}
    return pool

if __name__ == "__main__":
    from code_importer import bb_tableau
    from gcd.sampling.isd import isd_shortest_logical
    from gcd.sampling.pool_estimate import build_pool, nested_loss_masks

    T = ta.to_gf2_tableau(bb_tableau((6, 6))[2])
    n = T.shape[1] // 2

    print("single instance -- BB(6,6), 8 loss patterns, 1s budget")
    losses = [np.flatnonzero(np.random.default_rng(s).random(n) < 0.10).tolist()
              for s in range(8)]
    for label, sw in (("prange", None), ("cc swaps=4", 4), ("cc swaps=16", 16)):
        its, sup = [], []
        for lost in losses:
            r = (isd_shortest_logical(T, lost, 3, budget=1.0, rng=0) if sw is None
                 else cc_shortest_logical(T, lost, 3, budget=1.0, swaps=sw, rng=0))
            its.append(r["iters"]); sup.append(r["support_size"])
        print(f"  {label:<12} {np.mean(its):>7.0f} it/s   mean support {np.mean(sup):>6.2f}")

    print("\npool -- BB(6,6), 10s budget, 200 loss lists per rate")
    masks = nested_loss_masks(n, [0.10, 0.15, 0.20], 200, rng=7)
    for label, fn, kw in (("prange", build_pool, {}),
                          ("cc swaps=4", build_pool_cc, {"swaps": 4})):
        pool = fn(T, 3, budget=10.0, rng=0, **kw)
        cov = "  ".join(
            f"p={p:.2f} {100 * (pool.query(L)[0] >= 0).mean():5.1f}%"
            for p, L in masks.items())
        print(f"  {label:<12} {len(pool):>6} operators   {cov}")
