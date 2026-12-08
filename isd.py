"""Information-set decoding for short g-SPF logical operators.

A fast, randomised alternative to the CP-SAT minimisation in `generalised_spf`.
On codes up to n=49 it returns the exact minimum in well under a second; at n=72
it lands within a few percent of the ILP's answer in ~1-2s, where the ILP needs
tens of seconds and often hits its time cap.

Why it works
------------
Finding the shortest logical is a minimum-weight coset leader problem over GF(2):
choose bx, bz so that (xlogical + bx*T, zlogical + bz*T) has least joint support.
Greedy local search flips one generator at a time and gets stuck. Information-set
decoding instead takes a *global* step every iteration:

1. Draw a random qubit order.
2. Row-reduce the generators taking pivots in that order.
3. Reduce both logicals against the result, which zeroes their support on every
   pivot column.

The survivor is a fresh coset representative concentrated on the non-pivot
columns, so each iteration is an independent sample rather than a small step away
from the last one. This is the Prange strategy, the standard tool for estimating
quantum code distances (cf. QDistRnd and the qLDPC distance literature).

The g-SPF condition
-------------------
A reduced pair is only usable if its anticommutation set is odd, no larger than g,
and contains the target qubit. Plain ISD discards everything else, and the
rejection rate grows badly with size -- 0% at n=9 but 96% at n=72, so almost all
the work is wasted. `repair=True` (the default) instead nudges a rejected
candidate back into the feasible region by adding generators, descending first on
the constraint violation and then on support. That converts most rejects into
usable samples.

Measurements
------------
When measurements have already been performed, the logicals must commute with
them. Adding an arbitrary generator can break that, so the search is restricted to
the subgroup of generator combinations that commute with every measurement -- the
GF(2) null space of the symplectic products -- and the seed is taken from a
feasibility solve, which already satisfies them.
"""

import time

import numpy as np

import tableau as ta
import stabiliser_code as sc
from generalised_spf import generalised_spf_logical, update_T_and_logi_after_loss


# --------------------------------------------------------------------------
# GF(2) primitives
# --------------------------------------------------------------------------
def rref_gf2(M):
    """Row-reduced echelon form over GF(2). Returns (rows, pivot columns)."""
    M = np.ascontiguousarray(M, dtype=np.uint8).copy()
    n_rows, n_cols = M.shape
    pivots = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            M[[r, i]] = M[[i, r]]
        hit = np.nonzero(M[:, c])[0]
        hit = hit[hit != r]
        if hit.size:
            M[hit] ^= M[r]
        pivots.append(c)
        r += 1
    return M[:r], np.asarray(pivots, dtype=int)


def reduce_vector(v, R, pivots):
    """Reduce v modulo the row space, zeroing it on every pivot column."""
    v = np.asarray(v, dtype=np.uint8).copy()
    for i, c in enumerate(pivots):
        if v[c]:
            v ^= R[i]
    return v


def left_null_space(M):
    """Basis of {b : b @ M == 0 mod 2} for an (R, t) matrix M."""
    M = np.asarray(M, dtype=np.uint8)
    R, t = M.shape
    if t == 0:
        return np.eye(R, dtype=np.uint8)
    aug = np.hstack([M, np.eye(R, dtype=np.uint8)])
    rows, _ = rref_gf2(aug)
    null = [row[t:] for row in rows if not row[:t].any()]
    return (np.asarray(null, dtype=np.uint8) if null
            else np.zeros((0, R), dtype=np.uint8))


def support_and_anti(X, Z, m):
    """Joint support size, anticommutation count and mask for one or many pairs."""
    X = np.atleast_2d(np.asarray(X, dtype=np.uint8))
    Z = np.atleast_2d(np.asarray(Z, dtype=np.uint8))
    xx, xz = X[:, :m], X[:, m:]
    zx, zz = Z[:, :m], Z[:, m:]
    anti = (xx & zz) ^ (xz & zx)
    # signed counts: summing uint8 yields uint64, and `anti_n - g` would then
    # underflow to ~1e19 whenever the anticommutation set is smaller than g
    supp = (xx | xz | zx | zz).sum(axis=1, dtype=np.int64)
    return supp, anti.sum(axis=1, dtype=np.int64), anti


def violation(anti_n, anti_mask, g, target=None):
    """How far a pair is from satisfying the g-SPF condition. 0 means feasible.

    Counts the excess over g, a parity error, and a missing target separately, so
    the repair step has a gradient to follow rather than a yes/no test.
    """
    v = np.maximum(0, anti_n - g) + (anti_n % 2 == 0).astype(int)
    if target is not None:
        v = v + (1 - anti_mask[:, target].astype(int))
    return v


# --------------------------------------------------------------------------
# Problem reduction: strip lost qubits, mirroring generalised_spf_logical
# --------------------------------------------------------------------------
_BASIS_CACHE = {}


def logical_basis(T, logical_qubit=0):
    """`sc.initialise_logical_basis`, computed once per code.

    It costs ~280 ms at n=49 and does not depend on the loss pattern, yet
    `reduce_problem` needed it on every call -- which made it ~2/3 of the cost
    of every mid-sequence search. Copies are returned, so callers that modify
    their inputs cannot corrupt the cache.
    """
    T = np.asarray(T)
    key = (T.shape, T.tobytes(), logical_qubit)
    hit = _BASIS_CACHE.get(key)
    if hit is None:
        if len(_BASIS_CACHE) > 64:
            _BASIS_CACHE.clear()
        T2, xlog, zlog = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
        hit = (np.array(T2), np.array(xlog), np.array(zlog))
        _BASIS_CACHE[key] = hit
    return hit[0].copy(), hit[1].copy(), hit[2].copy()


def reduce_problem(tableau, lost_qubits, logical_qubit=0):
    """Returns (T_red, x_red, z_red, indices), or None if no clean logical exists."""
    T = ta.to_gf2_tableau(tableau)
    T2, xlog, zlog = logical_basis(T, logical_qubit=logical_qubit)
    T_red, x_red, z_red, indices, ok = update_T_and_logi_after_loss(
        T2, [xlog, zlog], list(lost_qubits))
    if not ok:
        return None
    return (np.asarray(T_red, dtype=np.uint8),
            np.asarray(x_red, dtype=np.uint8).ravel(),
            np.asarray(z_red, dtype=np.uint8).ravel(),
            np.asarray(indices))


def commuting_generators(T_red, measurements_red):
    """Generator combinations that commute with every measurement.

    Individual rows need not commute, so this returns a basis of the null space
    rather than a filtered subset of rows -- filtering would throw away most of
    the usable subgroup.
    """
    if len(measurements_red) == 0:
        return T_red
    m = T_red.shape[1] // 2
    meas = np.asarray(measurements_red, dtype=np.uint8)
    sx, sz = T_red[:, :m], T_red[:, m:]
    mx, mz = meas[:, :m], meas[:, m:]
    prods = (sx @ mz.T + sz @ mx.T) % 2          # (R, num_meas)
    basis = left_null_space(prods)
    if basis.shape[0] == 0:
        return np.zeros((0, T_red.shape[1]), dtype=np.uint8)
    return (basis @ T_red) % 2


# --------------------------------------------------------------------------
# Repair: push a rejected candidate back into the feasible region
# --------------------------------------------------------------------------
def repair_pair(rows, x, z, g, target=None, max_steps=24):
    """Greedy descent on the g-SPF violation, tie-breaking on support.

    Returns (x, z, True) once the pair is feasible, or the best effort and False.
    """
    m = x.size // 2
    if rows.shape[0] == 0:
        supp, an, am = support_and_anti(x, z, m)
        return x, z, bool(violation(an, am, g, target)[0] == 0)

    for _ in range(max_steps):
        supp, an, am = support_and_anti(x, z, m)
        cur_v = int(violation(an, am, g, target)[0])
        if cur_v == 0:
            return x, z, True

        best = None
        for X, Z in ((x ^ rows, np.broadcast_to(z, rows.shape)),
                     (np.broadcast_to(x, rows.shape), z ^ rows),
                     (x ^ rows, z ^ rows)):
            s, a_n, a_m = support_and_anti(X, Z, m)
            v = violation(a_n, a_m, g, target)
            # rank by violation first, support second
            key = v.astype(np.int64) * (m + 1) + s
            i = int(np.argmin(key))
            if v[i] < cur_v and (best is None or key[i] < best[0]):
                best = (int(key[i]), X[i].copy(), Z[i].copy())
        if best is None:
            break
        _, x, z = best

    supp, an, am = support_and_anti(x, z, m)
    return x, z, bool(violation(an, am, g, target)[0] == 0)


def shorten_pair(rows, x, z, g, target=None, max_sweeps=32):
    """Steepest descent on joint support, holding the g-SPF condition."""
    if rows.shape[0] == 0:
        return x, z
    m = x.size // 2
    best = int(support_and_anti(x, z, m)[0][0])
    for _ in range(max_sweeps):
        move = None
        for X, Z in ((x ^ rows, np.broadcast_to(z, rows.shape)),
                     (np.broadcast_to(x, rows.shape), z ^ rows),
                     (x ^ rows, z ^ rows)):
            s, a_n, a_m = support_and_anti(X, Z, m)
            ok = (violation(a_n, a_m, g, target) == 0) & (s < best)
            if not ok.any():
                continue
            i = int(np.argmin(np.where(ok, s, s.max() + 1)))
            if move is None or s[i] < move[0]:
                move = (int(s[i]), X[i].copy(), Z[i].copy())
        if move is None:
            break
        best, x, z = move
    return x, z


# --------------------------------------------------------------------------
# The search
# --------------------------------------------------------------------------
def isd_search(T_red, x_red, z_red, g, target=None, budget=1.0, iters=None,
               stall=None, repair=True, polish=True, rng=None):
    """Run ISD on an already-reduced problem. Returns the best pair found.

    Either `budget` (seconds) or `iters` bounds the run; `iters` wins if given.

    `stall` stops early once that many consecutive accepted samples have failed to
    improve on the best support. Small codes converge within a few hundred
    samples, so without it the budget is just a wall-clock floor and a 1s budget
    spends 0.999s re-finding the same answer.
    """
    rng = np.random.default_rng(rng)
    two_m = T_red.shape[1]
    m = two_m // 2
    t0 = time.perf_counter()

    best = None
    tried = accepted = repaired = since_gain = 0
    while True:
        if iters is not None:
            if tried >= iters:
                break
        elif time.perf_counter() - t0 > budget:
            break
        if stall is not None and since_gain >= stall:
            break
        tried += 1

        perm = rng.permutation(m)
        if target is not None:               # keep the target's support intact
            perm = np.concatenate([perm[perm != target], [target]])
        order = np.empty(two_m, dtype=int)
        order[0::2] = perm
        order[1::2] = perm + m

        R, piv = rref_gf2(T_red[:, order])
        xr = reduce_vector(x_red[order], R, piv)
        zr = reduce_vector(z_red[order], R, piv)
        x = np.empty(two_m, dtype=np.uint8); x[order] = xr
        z = np.empty(two_m, dtype=np.uint8); z[order] = zr

        supp, a_n, a_m = support_and_anti(x, z, m)
        ok = violation(a_n, a_m, g, target)[0] == 0
        if not ok and repair:
            x, z, ok = repair_pair(T_red, x, z, g, target)
            if ok:
                repaired += 1
        if not ok:
            continue

        accepted += 1
        if polish:
            x, z = shorten_pair(T_red, x, z, g, target)
        s = int(support_and_anti(x, z, m)[0][0])
        if best is None or s < best[0]:
            best = (s, x, z)
            since_gain = 0
        else:
            since_gain += 1

    return {"support": None if best is None else best[0],
            "x": None if best is None else best[1],
            "z": None if best is None else best[2],
            "iters": tried, "accepted": accepted, "repaired": repaired,
            "acceptance": accepted / tried if tried else 0.0,
            "stalled": stall is not None and since_gain >= stall,
            "elapsed": time.perf_counter() - t0}


# --------------------------------------------------------------------------
# Lee-Brickell: score every pair within p reduced rows of the information set
# --------------------------------------------------------------------------
def _information_set(rows, perm):
    """Row-reduce with pivots taken qubit by qubit in the order `perm`.
    Returns (E, piv) in original column indexing."""
    m = rows.shape[1] // 2
    order = np.empty(2 * m, dtype=int)
    order[0::2] = perm
    order[1::2] = perm + m
    Ep, pivp = rref_gf2(rows[:, order])
    E = np.zeros((Ep.shape[0], 2 * m), dtype=np.uint8)
    E[:, order] = Ep
    return E, order[pivp].astype(int)


def _row_sums(v, E, k):
    """v plus every sum of exactly k distinct rows of E (k = 0, 1 or 2)."""
    if k == 0:
        return v[None, :]
    if k == 1:
        return v ^ E
    i, j = np.triu_indices(E.shape[0], 1)
    return v ^ E[i] ^ E[j]


def _score_pairs(X, Z, m, g, target):
    """Joint support and g-validity of every pair in X x Z, as (|X|, |Z|) arrays."""
    xx, xz = X[:, None, :m], X[:, None, m:]
    zx, zz = Z[None, :, :m], Z[None, :, m:]
    anti = (xx & zz) ^ (xz & zx)
    na = anti.sum(axis=2, dtype=np.int64)
    ok = (na % 2 == 1) & (na <= g)
    if target is not None:
        ok &= anti[:, :, target].astype(bool)
    return (xx | xz | zx | zz).sum(axis=2, dtype=np.int64), ok


def lee_brickell_loop(rows, x_seed, z_seed, g, target=None, p=2, slack=2,
                      budget=1.0, iters=None, repair=True, polish="best", rng=None,
                      found=None):
    """Lee-Brickell ISD on a reduced problem, harvesting every valid pair it scores.

    Each elimination reduces both seeds against a random qubit-ordered
    information set, then scores every pair obtained by adding at most p
    reduced rows to the two halves together (about 2r^2 pairs for p = 2).
    Valid pairs within `slack` of the lightest found so far are kept; only the
    lightest per elimination is polished (`polish="best"`), and repair runs only
    when no pair in the neighbourhood is valid.

    found: dict {support mask bytes: (support, x, z)} in reduced coordinates;
    pairs are deduplicated by support here, before any lifting.
    """
    if p not in (0, 1, 2):
        raise ValueError("p must be 0, 1 or 2")
    rng = np.random.default_rng(rng)
    m = x_seed.size // 2
    found = {} if found is None else found
    splits = [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]
    t0 = time.perf_counter()
    lo = None
    tried = accepted = repaired = 0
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
        E, piv = _information_set(rows, perm)
        xr, zr = reduce_vector(x_seed, E, piv), reduce_vector(z_seed, E, piv)

        Xs = [_row_sums(xr, E, a) for a in range(p + 1)]
        Zs = [_row_sums(zr, E, b) for b in range(p + 1)]
        hits = []
        for a, b in splits:
            supp, ok = _score_pairs(Xs[a], Zs[b], m, g, target)
            if ok.any():
                I, J = np.nonzero(ok)
                hits.append((supp[I, J], Xs[a][I], Zs[b][J]))

        if hits:
            here = min(int(h[0].min()) for h in hits)
            lo = here if lo is None else min(lo, here)
            keep = [h[0] <= lo + slack for h in hits]
            X = np.vstack([h[1][k] for h, k in zip(hits, keep)])
            Z = np.vstack([h[2][k] for h, k in zip(hits, keep)])
            if len(X) == 0:
                continue
        elif repair:
            x, z, ok = repair_pair(rows, xr, zr, g, target)
            if not ok:
                continue
            repaired += 1
            X, Z = x[None, :].copy(), z[None, :].copy()
        else:
            continue
        accepted += 1

        if polish != "none":
            S = support_and_anti(X, Z, m)[0]
            for k in (range(len(X)) if polish == "all" else [int(np.argmin(S))]):
                X[k], Z[k] = shorten_pair(rows, X[k], Z[k], g, target)
        S = support_and_anti(X, Z, m)[0]
        lo = int(S.min()) if lo is None else min(lo, int(S.min()))
        mask = (X[:, :m] | X[:, m:] | Z[:, :m] | Z[:, m:]) != 0
        for key, x, z, s in zip((row.tobytes() for row in mask), X, Z, S.tolist()):
            if key not in found:
                found[key] = (s, x.copy(), z.copy())

    return {"found": found, "iters": tried, "accepted": accepted,
            "repaired": repaired, "elapsed": time.perf_counter() - t0}


def isd_shortest_logical(tableau, lost_qubits, g, target_qubit=None,
                         measurements=(), budget=1.0, iters=None, stall=None,
                         repair=True, polish=True, rng=None, logical_qubit=0):
    """Estimate the shortest g-SPF logical pair by information-set decoding.

    Drop-in alternative to `generalised_spf_logical(..., minimise_support=True)`.
    The returned support is an **upper bound** on the true minimum: exact in the
    large majority of cases below n~50, typically within a few percent above it.
    Use the ILP when you need a proven optimum.

    Returns a dict shaped like the solvers' results (`success`, `x`, `z`, ...)
    with full-width x and z, plus ISD diagnostics.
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
        # the seed must already commute with the measurements, and the search
        # must stay inside the subgroup that preserves that
        seed, early, _ = generalised_spf_logical(
            T, [mm.tolist() for mm in measurements], list(lost_qubits), g,
            target_qubit=target_qubit, minimise_support=False,
            logical_qubit=logical_qubit)
        if not seed["success"]:
            return {"success": False, "status_name": "no feasible seed", "x": None,
                    "z": None, "support_size": None, "early": bool(early)}
        x_red = np.asarray(seed["x"], dtype=np.uint8).ravel()[keep]
        z_red = np.asarray(seed["z"], dtype=np.uint8).ravel()[keep]
        meas_red = [mm[keep] for mm in measurements]
        rows = commuting_generators(T_red, meas_red)
    else:
        rows = T_red

    out = isd_search(rows, x_red, z_red, g, target=target_reduced, budget=budget,
                     iters=iters, stall=stall, repair=repair, polish=polish, rng=rng)
    if out["support"] is None:
        return {"success": False, "status_name": "no feasible pair found",
                "x": None, "z": None, "support_size": None, "early": False,
                **{k: out[k] for k in ("iters", "accepted", "repaired",
                                       "acceptance", "stalled", "elapsed")}}

    x_full = np.asarray(sc.restore_lost_qubits(out["x"], indices, n)).ravel()
    z_full = np.asarray(sc.restore_lost_qubits(out["z"], indices, n)).ravel()
    return {"success": True, "status_name": "isd", "x": x_full, "z": z_full,
            "support_size": out["support"], "early": False,
            **{k: out[k] for k in ("iters", "accepted", "repaired",
                                   "acceptance", "stalled", "elapsed")}}


if __name__ == "__main__":
    from code_importer import bb_tableau, rotated_surface_code
    from gspf_tests import test_gspf

    for name, Traw, g in [("surface d=5", rotated_surface_code(5)[2], 3),
                          ("BB(6,6)", bb_tableau((6, 6))[2], 3)]:
        T = ta.to_gf2_tableau(Traw)
        n = T.shape[1] // 2
        rng = np.random.default_rng(0)
        lost = np.flatnonzero(rng.random(n) < 0.10).tolist()
        res = isd_shortest_logical(T, lost, g, budget=1.0, rng=0)
        print(f"{name}: n={n}, {len(lost)} lost -> support {res['support_size']} "
              f"in {res['elapsed']:.2f}s "
              f"({res['iters']} iters, {res['acceptance']*100:.0f}% accepted, "
              f"{res['repaired']} repaired), "
              f"verified={test_gspf(T, res['x'], res['z'], [], lost, g=g)}")
