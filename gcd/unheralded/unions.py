"""Values of a route pool: k-step lookahead helpers and the union bounds
(coverage, exact, disjoint, LP packing, lpx, max-flow, control variates)."""

import numpy as np


_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


def popcount(x):
    """Vectorised popcount for int64 (n < 63 qubits)."""
    x = np.asarray(x, dtype=np.int64)
    return (_POP16[x & 0xFFFF] + _POP16[(x >> 16) & 0xFFFF]
            + _POP16[(x >> 32) & 0xFFFF] + _POP16[(x >> 48) & 0xFFFF])


def _coverage_pick(req_bits, w, p, m, scan=128, return_gains=False):
    """Up to m requirement sets chosen greedily for what they add to the union.

    The exact gain of adding R to the chosen family F is Pr[R alive, no member
    of F alive], an inclusion-exclusion over F per candidate. This factorises
    it as if the chosen sets failed independently given R:

        gain(R) = (1-p)^|R| * prod_j (1 - (1-p)^|F_j minus R|),

    (1-p)^|F_j minus R| being Pr[F_j alive | R alive]. A duplicate of a chosen
    set gains nothing, a set disjoint from all of them keeps its full weight.
    The running product is updated once per pick, so the fill costs about
    m * scan operations over the `scan` lightest candidates. With
    `return_gains` the gain each pick was made at is returned too.
    """
    order = np.argsort(w, kind="stable")[:scan]
    cand = req_bits[order]
    q = 1.0 - p
    gain = q ** w[order].astype(float)
    picked, gains = [], []
    for _ in range(m):
        i = int(np.argmax(gain))
        if gain[i] <= 0.0:
            break
        picked.append(i)
        gains.append(float(gain[i]))
        gain *= 1.0 - q ** popcount(cand[i] & ~cand).astype(float)
        gain[i] = -1.0
    if return_gains:
        return cand[picked], np.asarray(gains)
    return cand[picked]


def union_coverage(req_bits, p, m=16, scan=128):
    """Survival of the pool, scored for the length *and* variety of what is left.

    The m operators are taken greedily by `_coverage_pick`: the shortest first,
    then whichever adds most survival probability given those already taken. An
    operator contributes (1-p)^length, discounted by its overlap with the
    better ones -- a near-duplicate of a shorter operator adds almost nothing,
    one on fresh qubits nearly its full weight -- and the score is the sum,
    which telescopes to the union under the factorisation the gains assume. No
    inclusion-exclusion, so m can be larger than `union_exact` affords.
    """
    if req_bits.size == 0:
        return 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return 1.0
    _, gains = _coverage_pick(req_bits, w, p, m, scan, return_gains=True)
    return float(min(gains.sum(), 1.0))


def union_exact(req_bits, p, m=12, fill="lightest", scan=128):
    """Pr[some of the m lightest requirement sets is entirely alive]. Exact.

    The intersection of ``all of R_i alive`` over i in S is ``all of the union
    alive``, so inclusion-exclusion reads

        V = sum over nonempty S of (-1)^{|S|+1} (1-p)^{|union of R_i, i in S|},

    and every term is a popcount of an OR of bitmasks. The 2^m unions are built
    by doubling -- m vectorised operations, not a loop over subsets.

    This is V_m of the family whose m=1 member is (1-p)^L, the
    shortest-operator score, and whose limit is the full union. Being exact it
    carries no sampling noise, which is the whole point: at low loss the full
    union saturates and a Monte-Carlo estimate of it cannot resolve the actions
    at all (measured spread 1e-3 against a 1/256 granularity).

    Cancellation is not a concern in the affordable range: 2^m terms of
    magnitude <= 1 give an absolute error near 2^m * eps, about 1e-11 at m=16.

    `fill` decides which m sets enter the sum. "lightest" takes the m lightest
    in table order. That ignores overlap, and ties are common -- at the d=3
    surface code's first decision 56 sets tie at the cut-off weight -- so the
    kept sets, and the value, depend on row order: two mirror-image actions
    scored 0.908 and 0.890 against an exact 0.968 for both. "coverage" fills
    the slots greedily by `_coverage_pick`, which prefers sets that add
    survival probability the chosen ones do not already provide.
    """
    if req_bits.size == 0:
        return 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return 1.0
    m = int(min(m, req_bits.size))
    if fill == "coverage":
        bits = _coverage_pick(req_bits, w, p, m, scan)
        m = bits.size
    else:
        bits = req_bits[np.argsort(w, kind="stable")[:m]]

    u = np.zeros(1 << m, dtype=np.int64)
    for i in range(m):
        u[1 << i: 1 << (i + 1)] = u[:1 << i] | bits[i]
    S = np.arange(1 << m, dtype=np.int64)
    sign = np.where(popcount(S) % 2 == 1, 1.0, -1.0)
    val = (1.0 - p) ** popcount(u)
    return float(np.clip((sign[1:] * val[1:]).sum(), 0.0, 1.0))


def union_disjoint(req_bits, p, scan=256):
    """Exact union over a greedy maximal *disjoint* subfamily of requirement sets.

    Disjoint requirement sets make the survival events independent, so the union
    is a product and needs neither inclusion-exclusion nor sampling:

        V = 1 - prod_i (1 - (1-p)^{|R_i|})   over a pairwise disjoint family.

    That is O(c) rather than O(2^m), and unlike a truncation to the m lightest
    it keeps diversity by construction -- overlapping near-duplicates, which is
    what the lightest handful tends to be, contribute nothing to a union and are
    skipped here rather than crowding it out. Still a lower bound on the full
    union, since only a subfamily is used, but a better-structured one.

    See `disjointness.py`, where the same quantity is computed over a whole
    logical class as a loss-tolerance certificate.
    """
    if req_bits.size == 0:
        return 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return 1.0
    acc = np.int64(0)
    q = 1.0
    for i in np.argsort(w, kind="stable")[:scan]:
        m = req_bits[i]
        if m & acc:
            continue                      # overlaps what we already committed to
        acc |= m
        q *= 1.0 - (1.0 - p) ** int(w[i])
    return float(1.0 - q)


def _minimal_sets(req_bits):
    """Distinct inclusion-minimal requirement sets, lightest first."""
    r = np.unique(np.asarray(req_bits, dtype=np.int64))
    r = r[np.argsort(popcount(r), kind="stable")]
    keep = np.ones(r.size, dtype=bool)
    for i in range(r.size):
        if keep[i]:
            # proper supersets of r[i] sit later, being heavier
            sup = (r[i + 1:] & r[i]) == r[i]
            keep[i + 1:] &= ~sup
    return r[keep]


def union_lp(req_bits, p, scan=256, return_duals=False):
    """Survival of the pool, certified from below by a weighted fractional packing.

    For i.i.d. loss, Finner's inequality (Hoelder for product measures) gives,
    for any weights y >= 0 with sum_{i ni q} y_i <= 1 at every qubit q,

        Pr[no set survives] <= prod_i (1 - (1-p)^{|R_i|})^{y_i},

    because "R_i is hit" depends only on the qubits of R_i. The best such bound
    is a packing LP, the "flow" of the clutter weighted by survival:

        V = 1 - exp(-F),  F = max sum_i y_i c_i,  c_i = -log(1 - (1-p)^{|R_i|}).

    Integral y is a disjoint subfamily, so V >= `union_disjoint`; V never
    exceeds the true union of the sets it is given. Only distinct minimal
    sets enter (a superset has smaller c_i and uses more capacity), the
    `scan` lightest of them. With `return_duals` the qubit prices pi_q are
    returned too, as a dict {qubit: price}.
    """
    if req_bits.size == 0:
        return (0.0, {}) if return_duals else 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return (1.0, {}) if return_duals else 1.0
    r = _minimal_sets(req_bits)[:scan]
    w = popcount(r)
    c = -np.log1p(-(1.0 - p) ** w.astype(float))
    F, duals = _packing_lp(r, c)
    V = float(-np.expm1(-F))
    return (V, duals) if return_duals else V


def _packing_lp(r, c):
    """max sum_i c_i y_i over y >= 0 with sum_{i ni q} y_i <= 1 at every qubit.
    Returns (value, {qubit: dual price})."""
    if r.size == 1:
        return float(c[0]), {}
    used = int(np.bitwise_or.reduce(r))
    qubits = [q for q in range(used.bit_length()) if (used >> q) & 1]
    A = np.array([(r >> q) & 1 for q in qubits], dtype=float)
    from scipy.optimize import linprog
    res = linprog(-c, A_ub=A, b_ub=np.ones(len(qubits)), bounds=(0, None),
                  method="highs")
    if res.status != 0:
        return float(c.max()), {}
    return float(-res.fun), {q: float(-u) for q, u in
                              zip(qubits, res.ineqlin.marginals)}


def union_lpx(req_bits, p, m=12, scan=256):
    """The larger of two certified lower bounds on the survival of the pool.

    `union_lp` (the survival-weighted packing LP) is tight when the routes are
    spread over different qubits and loose when they overlap heavily, since
    the capacity constraints then cut every weight to a fraction.
    `union_exact` over `m` coverage-picked sets is exact for those few sets,
    which is the overlapping case, and blind to the rest. Both are lower
    bounds on Pr[some set survives], so the maximum is one too. On the n <= 10
    benchmark codes (strict convention, g=3) the k=1 rollout with this value
    falls 0.064 short of the optimum summed over 18 cells, against 0.219 for
    `union_coverage` and 0.051 for the exact union of the whole pool.
    """
    if req_bits.size == 0:
        return 0.0
    return max(union_lp(req_bits, p, scan),
               union_exact(req_bits, p, m=m, fill="coverage"))


def max_flow(req_bits, scan=256, n=None):
    """The fractional packing number tau* of the requirement sets: the note's
    unweighted "max flow", every route counting 1 whatever its length.

    A count, not a probability: at most the number of qubits involved. An
    empty requirement set (an operator already complete) makes the packing
    unbounded; it is returned as `n` + 1 (n defaulting to 63), above any
    finite value. Only distinct minimal sets enter, the `scan` lightest.
    """
    if req_bits.size == 0:
        return 0.0
    if (np.asarray(req_bits) == 0).any():
        return float((63 if n is None else n) + 1)
    r = _minimal_sets(req_bits)[:scan]
    return _packing_lp(r, np.ones(r.size))[0]


def _pack_losses(rng, samples, n, p):
    """`samples` i.i.d. loss patterns as int64 bitmasks over n qubits."""
    bits = (rng.random((samples, n)) < p)
    return (bits.astype(np.int64) * (1 << np.arange(n, dtype=np.int64))).sum(axis=1)


def _greedy_disjoint(req_bits, w, order):
    """Greedy maximal pairwise-disjoint subfamily. Returns (masks, weights)."""
    acc = np.int64(0)
    fam, fw = [], []
    for i in order:
        m = np.int64(req_bits[i])
        if m & acc:
            continue
        acc |= m
        fam.append(m)
        fw.append(int(w[i]))
    return fam, fw


def union_cv(req_bits, p, samples=256, scan=256, rng=None, L=None):
    """Union probability by control variate on the disjoint family.

    At low loss the union saturates near 1 and what distinguishes two actions
    lives in the complement, a rare event: crude Monte Carlo needs ~1/(S*Vbar)
    relative accuracy, so resolving Vbar ~ 1e-3 to 10% takes ~1e5 draws against
    the few hundred we can afford. That is why the sampled union went blind.

    The disjoint subfamily has an exactly known union -- disjoint supports make
    the survival events independent, so it is a closed-form product -- and its
    indicator is dominated by the full one. Using it as a control variate,

        Vhat = V_disj + mean_s [ 1{some operator survives L_s}
                               - 1{some family member survives L_s} ],

    which is unbiased for the union over the operators considered, and whose
    variance is that of the *difference*. That difference is nonzero only on
    draws killing the whole disjoint family while something outside it lives --
    vanishingly rare as p falls. So the estimator degrades to the exact product
    when the event is rare and to plain Monte Carlo when it is not, instead of
    forcing a choice between the two.
    """
    if req_bits.size == 0:
        return 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return 1.0
    order = np.argsort(w, kind="stable")[:scan]
    fam, fw = _greedy_disjoint(req_bits, w, order)

    q = 1.0
    for ww in fw:
        q *= 1.0 - (1.0 - p) ** ww
    v_disj = 1.0 - q
    if len(fam) == len(order):
        return v_disj                      # family is everything: already exact

    rng = np.random.default_rng(rng)
    if L is None:
        L = _pack_losses(rng, samples, 63, p)
    cap = req_bits[order]
    A = ((cap[:, None] & L[None, :]) == 0).any(axis=0).astype(np.float64)
    famarr = np.asarray(fam, dtype=np.int64)
    F = ((famarr[:, None] & L[None, :]) == 0).any(axis=0).astype(np.float64)

    # optimal control-variate coefficient, not beta = 1. Fixing beta = 1 injects
    # the control's variance whenever the raw indicator has less of its own --
    # at V = 1 crude Monte Carlo is exact and beta = 1 made this estimator
    # *worse*. beta = Cov(A,F)/Var(F) collapses to 0 exactly in that case.
    varF = F.var()
    beta = (np.cov(A, F, bias=True)[0, 1] / varF) if varF > 1e-12 else 0.0
    return float(np.clip(A.mean() + beta * (v_disj - F.mean()), 0.0, 1.0))


def union_strat(req_bits, p, samples=256, scan=256, rng=None, floor_eps=1e-9):
    """Union probability by stratifying on the number of losses.

    Estimates the complement Vbar = Pr[no operator survives], which is where the
    information is when the union saturates. Conditioning on the number of
    losses among the qubits that matter gives exact stratum weights, and the
    structure supplies a floor: hitting c pairwise disjoint requirement sets
    needs c distinct losses, so

        Vbar = 0 whenever fewer than c qubits are lost,

    with c the greedy disjoint family size. At low loss that is almost the whole
    probability mass, skipped exactly rather than sampled. Samples are then
    allocated across the surviving strata in proportion to their weight.
    """
    if req_bits.size == 0:
        return 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return 1.0
    order = np.argsort(w, kind="stable")[:scan]
    cap = req_bits[order]
    fam, _ = _greedy_disjoint(req_bits, w, order)
    c = len(fam)

    relevant = np.int64(0)
    for m in cap:
        relevant |= np.int64(m)
    pos = [i for i in range(63) if (int(relevant) >> i) & 1]
    m_rel = len(pos)
    if m_rel == 0:
        return 1.0
    if c > m_rel:
        return 1.0

    # exact stratum weights: only losses inside the relevant set matter
    from math import comb
    js = np.arange(c, m_rel + 1)
    wts = np.array([comb(m_rel, int(j)) * (p ** int(j)) * ((1 - p) ** (m_rel - int(j)))
                    for j in js])
    keep = wts > floor_eps
    js, wts = js[keep], wts[keep]
    if js.size == 0:
        return 1.0                         # no reachable stratum can fail

    rng = np.random.default_rng(rng)
    alloc = np.maximum(1, np.round(samples * wts / wts.sum()).astype(int))
    posarr = np.asarray(pos, dtype=np.int64)
    vbar = 0.0
    for j, wt, s in zip(js, wts, alloc):
        fails = 0
        for _ in range(int(s)):
            sub = posarr[rng.permutation(m_rel)[:int(j)]]
            loss = np.int64(0)
            for b in sub:
                loss |= np.int64(1) << np.int64(b)
            if not ((cap & loss) == 0).any():
                fails += 1
        vbar += wt * (fails / int(s))
    return float(np.clip(1.0 - vbar, 0.0, 1.0))
