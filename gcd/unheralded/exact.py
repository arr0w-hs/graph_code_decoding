"""The exact optimum: backward induction over the unheralded-loss MDP."""

import numpy as np

from .tables import DEAD, MEAS, UNTOUCHED, X_, Y_, Z_
from .unions import popcount


def _untested_union(bits, p):
    """Pr[some set in `bits` (int64 masks) has every qubit alive]. Exact, by
    summing over the loss patterns of the qubits involved (few: these are
    untested anticommutation sets)."""
    bits = np.unique(np.asarray(bits, dtype=np.int64))
    if (bits == 0).any():
        return 1.0
    u = int(np.bitwise_or.reduce(bits))
    qs = [q for q in range(63) if (u >> q) & 1]
    k = len(qs)
    pats = np.arange(1 << k, dtype=np.int64)
    L = np.zeros(1 << k, dtype=np.int64)
    for j, q in enumerate(qs):
        L |= ((pats >> j) & 1) << q
    alive = ((bits[:, None] & L[None, :]) == 0).any(axis=0)
    cnt = popcount(pats)
    return float((p ** cnt * (1.0 - p) ** (k - cnt))[alive].sum())


def exact_optimum(table, p, trust_output=True, return_values=False,
                  exact_done=False):
    """Optimal completion probability, and the optimal action at each state.

    Backward induction over the MDP, memoised on the per-qubit status vector.
    Because the set of usable operators is a deterministic function of the
    state, it can be threaded down the recursion as a mask rather than
    recomputed, and with n < 63 the per-operator sets fit in int64 bitmasks --
    which turns the per-state work into a handful of vectorised operations.

    Actions are restricted to (q, P) such that some usable operator carries P at
    q. That is without loss of generality: a qubit no usable operator acts on
    can be skipped, since measuring it changes nothing; and a basis no usable
    operator carries keeps only the operators acting as I there, a subset of
    those that simply avoid q, so it is dominated by not measuring q at all.

    Under trust_output=False a finished state is worth the chance that the
    untested anticommutation qubits survive. By default that is the best single
    finished operator's, which slightly under-values a state with several;
    `exact_done=True` takes the exact union over all of them, which is what
    `run_trial` checks, and makes this the matching reference.

    Returns (value, policy) with policy mapping a state tuple to (q, P), or
    (value, policy, values) when `return_values`, where `values` is the whole
    optimal value function keyed by state -- the exact V* that
    `infobound` needs as its reference penalty generator.
    """
    n, target = table.n, table.target
    K = len(table)
    if K == 0:
        return 0.0, {}
    if n >= 63:
        raise ValueError("exact solution is for small codes; n < 63 required")

    bit = (1 << np.arange(n, dtype=np.int64))

    def pack(mask2d):
        return (mask2d.astype(np.int64) * bit).sum(axis=1)

    anti_free = table.anti.copy()
    rem_base = table.supp & ~table.anti
    if target is not None:
        anti_free[:, target] = False
        rem_base = rem_base.copy()
        rem_base[:, target] = False

    supp_bits = pack(table.supp)
    rem_bits = pack(rem_base)
    anti_bits = pack(table.anti)
    antifree_bits = pack(anti_free)
    basis = table.basis
    q_one = 1.0 - p

    # per-action masks: which operators stay usable after measuring P at q
    keep = {(q, P): (~table.anti[:, q] & ((basis[:, q] == 0) | (basis[:, q] == P)))
            for q in range(n) for P in (X_, Z_, Y_)}
    kills = {q: ~table.supp[:, q] for q in range(n)}

    memo, policy = {}, {}

    def value(state, live):
        hit = memo.get(state)
        if hit is not None:
            return hit
        if not live.any():
            memo[state] = 0.0
            return 0.0

        meas_bits = untouched_bits = 0
        for q, st in enumerate(state):
            if st == UNTOUCHED:
                untouched_bits |= 1 << q
            elif st != DEAD:
                meas_bits |= 1 << q

        # an operator is finished when everything it still needs is measured
        done = live & ((rem_bits & ~np.int64(meas_bits)) == 0)
        best = 0.0
        if done.any():
            if trust_output:
                best = 1.0
            else:
                # the anticommutation set was never measured, so never tested
                untested = antifree_bits[done] & ~np.int64(meas_bits)
                if exact_done:
                    best = _untested_union(untested, p)
                else:
                    cnt = np.array([bin(int(v)).count("1") for v in untested])
                    best = float((q_one ** cnt).max())
            if best >= 1.0:
                memo[state] = best
                return best

        avail = np.where(live, rem_bits & ~np.int64(meas_bits)
                         & np.int64(untouched_bits), 0)
        union = int(np.bitwise_or.reduce(avail)) if avail.size else 0
        if union == 0:
            memo[state] = best
            return best

        actions = []
        while union:
            low = union & -union
            q = low.bit_length() - 1
            union ^= low
            sel = (avail >> np.int64(q)) & 1 != 0
            for P in np.unique(basis[sel, q]):
                actions.append((q, int(P)))

        best_a = None
        for (q, P) in actions:
            alive = list(state); alive[q] = MEAS[P]
            gone = list(state); gone[q] = DEAD
            v = (q_one * value(tuple(alive), live & keep[(q, P)])
                 + p * value(tuple(gone), live & kills[q]))
            if v > best:
                best, best_a = v, (q, P)
        if best_a is not None:
            policy[state] = best_a
        memo[state] = best
        return best

    start = tuple([UNTOUCHED] * n)
    val = value(start, np.ones(K, dtype=bool))
    if return_values:
        return float(val), policy, memo
    return float(val), policy
