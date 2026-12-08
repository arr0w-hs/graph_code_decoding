"""How many representatives of a logical class have pairwise disjoint supports.

The quantity
------------
Fix a nontrivial logical class -- a coset $v_0 + \\mathrm{rowsp}(T)$ -- and ask
for the largest set of representatives whose supports are pairwise disjoint.
Call it $c$. It is a clique problem: vertices are representatives, edges join
disjoint pairs, and $c$ pairwise disjoint operators is a $c$-clique in that
graph. Related to the disjointness of Jochym-O'Connor, Kubica and Yoder, which
bounds the level of the Clifford hierarchy reachable by transversal gates;
check their definition before identifying the two, since the conventions differ
in the details.

Why it is worth computing here
------------------------------
Disjoint supports under i.i.d. loss are *independent* survival events, so with
representatives of weights $w_1,\\dots,w_c$,

    Pr[some representative survives] = 1 - prod_i (1 - (1-p)^{w_i}),

an equality rather than a bound, in closed form, with no sampling. That makes
$c$ a directly usable loss-tolerance certificate: the surface code at $d=7$ has
seven disjoint weight-7 representatives, hence survives $p=0.05$ loss with
probability $0.99977$.

Why it is cheap
---------------
Disjoint supports cannot overlap, so their weights sum to at most $n$ and

    c <= floor(n / w_min).

The search is therefore never for a clique bigger than a handful, which greedy
handles easily, and reaching the bound *certifies* the answer -- which is what
happens on every surface code tested. For the bound to be a proof rather than a
heuristic it needs a certified $w_min$, i.e. a *lower* bound on the coset
minimum; `lower_bound.coset_relaxation_bound` supplies exactly that, so the two
modules compose into a rigorous bracket.

Directions
----------
The clique size is a lower bound (the harvest samples the coset; max-clique is
NP-hard) and `floor(n/w_min)` an upper bound, so the result is a bracket. It
closes on the surface codes and stays open on BB(6,6).
"""

import time

import numpy as np

import tableau as ta
import stabiliser_code as sc
from gcd.sampling.isd import rref_gf2, reduce_vector
from gcd.sampling.lower_bound import _logical_basis, coset_relaxation_bound


def harvest_coset(T, v0, n, budget=2.0, iters=None, rng=None):
    """Distinct supports of low-weight representatives of v0 + rowsp(T).

    Prange: a random information set, one elimination, reduce v0 against it.
    Unlike `isd_search` every distinct support is kept rather than only the
    best, because what is wanted here is coverage of the coset, not its minimum.
    """
    rng = np.random.default_rng(rng)
    T = np.ascontiguousarray(T, dtype=np.uint8)
    v0 = np.asarray(v0, dtype=np.uint8).ravel()
    two_m = T.shape[1]
    seen, sup = set(), []
    t0 = time.perf_counter()
    tried = 0
    while True:
        if iters is not None:
            if tried >= iters:
                break
        elif time.perf_counter() - t0 > budget:
            break
        tried += 1
        perm = rng.permutation(n)
        order = np.empty(two_m, dtype=int)
        order[0::2] = perm
        order[1::2] = perm + n
        R, piv = rref_gf2(T[:, order])
        v = np.empty(two_m, dtype=np.uint8)
        v[order] = reduce_vector(v0[order], R, piv)
        s = (v[:n] | v[n:]).astype(bool)
        if not s.any():
            continue                      # landed on a stabiliser, not a logical
        key = s.tobytes()
        if key not in seen:
            seen.add(key)
            sup.append(s)
    if not sup:
        return np.zeros((0, n), dtype=bool)
    return np.array(sup, dtype=bool)


def max_disjoint(S, cap=1500, restarts=200, rng=None):
    """Largest pairwise-disjoint subset found. Returns (size, row indices into S).

    The disjointness graph is one boolean matrix product -- the same primitive
    `Pool.query` uses -- and the clique is then greedy on degree with random
    tie-breaking, restarted. Only the lightest `cap` supports are considered:
    heavy ones cannot be part of a large disjoint family, since the weights must
    sum to at most n.
    """
    if S.shape[0] == 0:
        return 0, np.zeros(0, dtype=int)
    w = S.sum(axis=1)
    keep = np.argsort(w, kind="stable")[:cap]
    Sk = S[keep]
    A = (Sk.astype(np.uint8) @ Sk.astype(np.uint8).T) == 0
    np.fill_diagonal(A, False)

    rng = np.random.default_rng(rng)
    best = []
    for _ in range(restarts):
        cand = np.ones(Sk.shape[0], dtype=bool)
        clique = []
        while cand.any():
            idx = np.nonzero(cand)[0]
            deg = A[np.ix_(idx, idx)].sum(axis=1)
            top = idx[deg == deg.max()]
            v = int(top[rng.integers(top.size)])
            clique.append(v)
            cand &= A[v]
        if len(clique) > len(best):
            best = clique
    return len(best), keep[np.asarray(best, dtype=int)]


def survival(weights, p):
    """Pr[some of a *disjoint* family survives i.i.d. loss at rate p]. Exact.

    Disjoint supports make the survival events independent, so the union is a
    product. No inclusion-exclusion, no sampling, O(c).
    """
    q = 1.0
    for w in np.asarray(weights).ravel():
        q *= 1.0 - (1.0 - p) ** int(w)
    return float(1.0 - q)


def disjointness(tableau, logical_qubit=0, budget=2.0, cap=1500, restarts=200,
                 certify=True, coset_time=10.0, rng=None, classes=("X", "Z")):
    """Bracket the disjointness of each logical class of a code.

    Returns a dict per class with the clique found (a lower bound), the
    certified upper bound `floor(n / w_min)`, and whether they meet.

    `certify` runs `lower_bound.coset_relaxation_bound` for a *proved* lower
    bound on the coset minimum. Without it the harvest's lightest representative
    is used instead, which makes the upper bound a heuristic -- ISD only bounds
    the minimum from above, so an unfound lighter operator would raise
    `floor(n / w_min)` and the "bound" could be violated.
    """
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    basis = _logical_basis(T, logical_qubit=logical_qubit)
    T2, xlog, zlog = basis
    T2 = np.asarray(T2, dtype=np.uint8)

    certified = {}
    if certify:
        rel = coset_relaxation_bound(T, [], g=1, target_qubit=None,
                                     coset_time=coset_time, basis=basis,
                                     logical_qubit=logical_qubit)
        for tag in ("x", "z"):
            if rel.get("pieces", {}).get(tag) is not None:
                certified[tag.upper()] = rel["pieces"][tag]

    out = {"n": n, "classes": {}}
    for tag, v0 in (("X", xlog), ("Z", zlog)):
        if tag not in classes:
            continue
        t0 = time.perf_counter()
        S = harvest_coset(T2, v0, n, budget=budget, rng=rng)
        t_h = time.perf_counter() - t0
        t0 = time.perf_counter()
        c, idx = max_disjoint(S, cap=cap, restarts=restarts, rng=rng)
        t_c = time.perf_counter() - t0

        w_found = int(S.sum(axis=1).min()) if S.shape[0] else None
        piece = certified.get(tag)
        w_cert = int(piece["bound"]) if piece else None
        w_use = w_cert if w_cert else w_found
        upper = (n // w_use) if w_use else None
        weights = S[idx].sum(axis=1).tolist() if c else []
        out["classes"][tag] = {
            "reps": int(S.shape[0]), "w_min_found": w_found,
            "w_min_certified": w_cert,
            "certified_status": piece["status"] if piece else None,
            "disjoint": int(c), "upper": upper,
            "exact": bool(upper is not None and c == upper),
            "weights": weights, "supports": S[idx] if c else None,
            "t_harvest": t_h, "t_clique": t_c,
        }
    return out


if __name__ == "__main__":
    from code_importer import rotated_surface_code, bb_tableau

    cases = [("surface d=3", rotated_surface_code(3)[2]),
             ("surface d=5", rotated_surface_code(5)[2]),
             ("surface d=7", rotated_surface_code(7)[2]),
             ("BB(6,6)",     bb_tableau((6, 6))[2])]
    print(f"{'code':<12}{'cls':>4}{'reps':>7}{'w_min':>7}{'cert':>6}"
          f"{'disjoint':>10}{'upper':>7}{'':>4}{'P(survive) p=0.05':>18}")
    for name, Traw in cases:
        res = disjointness(Traw, budget=2.0, rng=0)
        for tag, r in res["classes"].items():
            mark = "exact" if r["exact"] else ""
            ps = survival(r["weights"], 0.05) if r["weights"] else float("nan")
            print(f"{name:<12}{tag:>4}{r['reps']:>7}{r['w_min_found']:>7}"
                  f"{str(r['w_min_certified']):>6}{r['disjoint']:>10}"
                  f"{str(r['upper']):>7}{mark:>7}{ps:>15.5f}")
