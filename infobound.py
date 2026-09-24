"""Information-relaxation upper bounds on the unheralded optimum.

Why
---
Sections of `unheralded` compare policies against the *heralded* bound: told the
loss pattern in advance you pick a surviving operator and measure it out. That
bound is not attainable. At the $d=3$ surface code with $p=0.30$ it reads
$0.9799$ while the exact optimum is $0.9075$ and our best policy achieves
$0.9075$ -- optimal, and still $0.072$ short. Measuring policies against an
unreachable reference makes an irreducible cost look like a deficiency, so the
useful thing to tighten is the bound, not the policy.

The construction
----------------
Brown, Smith and Sun's information-relaxation duality. Hand the player the whole
loss vector -- that is the heralded relaxation -- but charge a penalty for using
information it should not yet have:

    V*  <=  E_L [ max over paths ( R - sum_t pi_t ) ],
    pi_t = Vtilde(s_{t+1}) - E[ Vtilde(s_{t+1}) | s_t, a_t ].

The penalty is a martingale difference, so E[pi_t | F_t] = 0 for *any*
Vtilde and any non-anticipative policy. Hence for the optimal policy mu,
E[R(mu) - sum pi_t(mu)] = E[R(mu)] = V*, and since mu's realised path is one of
the paths the inner maximisation ranges over, the right-hand side is at least
V*. Validity needs nothing from Vtilde; only tightness does.

Two properties make it checkable rather than merely plausible:

  Vtilde = 0   penalties vanish and the bound is exactly the heralded bound;
  Vtilde = V*  the bound collapses to V* exactly.

Both are asserted in `validate`, against the independently computed optimum.

Scope
-----
The inner maximisation is a deterministic longest-path problem over measurement
sequences -- every outcome is known once L is fixed -- and `exact_inner` solves
it by memoised recursion. That is affordable while the reachable state space is,
which in practice means n <= 9. `beam_inner` trades exactness for scale: it is a
*lower* bound on the inner maximum, so the result is an estimate rather than a
certificate, and `validate` reports how much it loses where both can be run.
"""

import time
from functools import lru_cache

import numpy as np

from unheralded import (DEAD, MEAS, MEAS_BASIS, UNTOUCHED, X_, Y_, Z_,
                        OperatorTable, exact_optimum, heralded_success,
                        popcount, sample_losses, union_disjoint)


class Relaxation:
    """The per-sample inner problem: all outcomes known, penalties charged."""

    def __init__(self, table, p, trust_output=True):
        if table.n >= 63:
            raise ValueError("int64 masks; need n < 63")
        t = self.table = table
        self.n, self.p, self.trust_output = t.n, p, trust_output
        bit = (1 << np.arange(t.n, dtype=np.int64))

        req = t.supp & ~t.anti
        if not trust_output:
            req = t.supp.copy()
        req = req.copy()
        anti_free = t.anti.copy()
        if t.target is not None:
            req[:, t.target] = False
            anti_free[:, t.target] = False
        self.req0 = (req.astype(np.int64) * bit).sum(axis=1)
        self.antifree = (anti_free.astype(np.int64) * bit).sum(axis=1)
        self.keep = {(q, P): (~t.anti[:, q] & ((t.basis[:, q] == 0) |
                                               (t.basis[:, q] == P)))
                     for q in range(t.n) for P in (X_, Z_, Y_)}
        self.kills = {q: ~t.supp[:, q] for q in range(t.n)}

    # -- terminal test ---------------------------------------------------
    def _reward(self, live, req, meas_bits, loss_bits):
        """1 if some live operator is finished, honouring the convention."""
        done = live & ((req & ~np.int64(meas_bits)) == 0)
        if not done.any():
            return None
        if self.trust_output:
            return 1.0
        # the anticommutation set is never measured, so ground truth decides
        untested = self.antifree[done] & ~np.int64(meas_bits)
        return 1.0 if ((untested & np.int64(loss_bits)) == 0).any() else 0.0

    def _actions(self, live, req, meas_bits, untouched_bits):
        avail = np.where(live, req & ~np.int64(meas_bits) & np.int64(untouched_bits), 0)
        union = int(np.bitwise_or.reduce(avail)) if avail.size else 0
        out = []
        while union:
            low = union & -union
            q = low.bit_length() - 1
            union ^= low
            sel = (avail >> np.int64(q)) & 1 != 0
            for P in np.unique(self.table.basis[sel, q]):
                out.append((q, int(P)))
        return out


def exact_inner(rel, loss, vtilde):
    """Exact max over paths of (reward - accumulated penalty), for one L.

    Deterministic: with L fixed, attempting q lands or fails by L[q], so this is
    a longest path over states rather than a decision problem under uncertainty.
    """
    n, p = rel.n, rel.p
    loss_bits = int((np.asarray(loss, dtype=np.int64) *
                     (1 << np.arange(n, dtype=np.int64))).sum())
    memo = {}

    def go(state, live, req):
        hit = memo.get(state)
        if hit is not None:
            return hit
        meas_bits = untouched_bits = 0
        for q, st in enumerate(state):
            if st == UNTOUCHED:
                untouched_bits |= 1 << q
            elif st != DEAD:
                meas_bits |= 1 << q

        r = rel._reward(live, req, meas_bits, loss_bits) if live.any() else 0.0
        if r is not None:
            memo[state] = r
            return r
        if not live.any():
            memo[state] = 0.0
            return 0.0

        best = 0.0
        for (q, P) in rel._actions(live, req, meas_bits, untouched_bits):
            clear = ~np.int64(1 << q)
            la, ra = live & rel.keep[(q, P)], req & clear
            ld, rd = live & rel.kills[q], req & clear
            sa = list(state); sa[q] = MEAS[P]; sa = tuple(sa)
            sd = list(state); sd[q] = DEAD;    sd = tuple(sd)

            va = vtilde(sa, la, ra)
            vd = vtilde(sd, ld, rd)
            expected = (1.0 - p) * va + p * vd
            if (loss_bits >> q) & 1:
                pen, nxt = vd - expected, go(sd, ld, rd)
            else:
                pen, nxt = va - expected, go(sa, la, ra)
            best = max(best, nxt - pen)
        memo[state] = best
        return best

    K = len(rel.table)
    return go(tuple([UNTOUCHED] * n), np.ones(K, dtype=bool), rel.req0.copy())


def beam_inner(rel, loss, vtilde, width=12, max_steps=None):
    """Beam search over paths. A *lower* bound on the inner maximum.

    Used where `exact_inner` cannot run. Because it under-computes the inner
    max, the resulting figure is an estimate of the bound and not a certificate.

    Nodes are ranked by accumulated objective *plus* Vtilde at the state, not by
    accumulated objective alone. Vtilde is an estimate of the value still to
    come, so this is the A* ordering; ranking on the accumulated part by itself
    prefers whatever has collected penalty early, which is close to
    uninformative about the final objective and measured a shortfall of 0.10
    against the exact solve at n=7 -- a width of 32 barely improved on 12,
    which is the signature of a bad priority rather than too narrow a beam.
    """
    n, p = rel.n, rel.p
    loss_bits = int((np.asarray(loss, dtype=np.int64) *
                     (1 << np.arange(n, dtype=np.int64))).sum())
    K = len(rel.table)
    max_steps = n if max_steps is None else max_steps
    beam = [(0.0, tuple([UNTOUCHED] * n), np.ones(K, dtype=bool), rel.req0.copy())]
    best = 0.0
    for _ in range(max_steps):
        nxt = []
        for acc, state, live, req in beam:
            meas_bits = untouched_bits = 0
            for q, st in enumerate(state):
                if st == UNTOUCHED:
                    untouched_bits |= 1 << q
                elif st != DEAD:
                    meas_bits |= 1 << q
            if live.any():
                r = rel._reward(live, req, meas_bits, loss_bits)
                if r is not None:
                    best = max(best, acc + r)
                    continue
            else:
                best = max(best, acc)
                continue
            for (q, P) in rel._actions(live, req, meas_bits, untouched_bits):
                clear = ~np.int64(1 << q)
                la, ra = live & rel.keep[(q, P)], req & clear
                ld, rd = live & rel.kills[q], req & clear
                sa = list(state); sa[q] = MEAS[P]; sa = tuple(sa)
                sd = list(state); sd[q] = DEAD;    sd = tuple(sd)
                va, vd = vtilde(sa, la, ra), vtilde(sd, ld, rd)
                expected = (1.0 - p) * va + p * vd
                if (loss_bits >> q) & 1:
                    nxt.append((acc - (vd - expected), sd, ld, rd))
                else:
                    nxt.append((acc - (va - expected), sa, la, ra))
        if not nxt:
            break
        nxt.sort(key=lambda z: -(z[0] + vtilde(z[1], z[2], z[3])))
        beam = nxt[:width]
    for acc, _s, live, _r in beam:
        best = max(best, acc)
    return best


# --------------------------------------------------------------------------
# Penalty generators
# --------------------------------------------------------------------------
def vtilde_zero(state, live, req):
    """No penalty: the bound degenerates to the heralded relaxation."""
    return 0.0


def make_vtilde_exact(values, default=0.0):
    """The true optimal value function, from `exact_optimum(return_values=True)`."""
    def f(state, live, req):
        return values.get(state, default)
    return f


def make_vtilde_disjoint(p, scan=256):
    """A computable surrogate: the closed-form union over a disjoint subfamily."""
    def f(state, live, req):
        if not live.any():
            return 0.0
        return union_disjoint(req[live], p, scan)
    return f


def make_vtilde_length(p):
    """(1-p)^L for the shortest live operator: the cheapest surrogate of all."""
    def f(state, live, req):
        if not live.any():
            return 0.0
        w = popcount(req[live])
        return float((1.0 - p) ** int(w.min()))
    return f


def bound(table, p, vtilde, losses, trust_output=True, inner="exact", width=12):
    """Monte-Carlo estimate of the information-relaxation bound."""
    rel = Relaxation(table, p, trust_output=trust_output)
    solve = exact_inner if inner == "exact" else (
        lambda r, l, v: beam_inner(r, l, v, width=width))
    vals = [solve(rel, np.asarray(l, dtype=bool), vtilde) for l in losses]
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def make_vtilde_blend(p, alpha=0.5, scale=1.0, scan=256):
    """A parametric penalty generator spanning the two cheap surrogates.

    `alpha` interpolates between the shortest-operator value (1-p)^L and the
    closed-form union over a disjoint subfamily; `scale` fixes magnitude, which
    matters because the martingale penalty is linear in Vtilde, so a surrogate
    with the right shape but the wrong size still generates a weak penalty.
    `scale=0` recovers the heralded bound.
    """
    def f(state, live, req):
        if not live.any():
            return 0.0
        r = req[live]
        w = popcount(r)
        v_len = float((1.0 - p) ** int(w.min()))
        v_un = union_disjoint(r, p, scan) if alpha > 0.0 else 0.0
        return float(np.clip(scale * (alpha * v_un + (1.0 - alpha) * v_len),
                             0.0, 1.0))
    return f


def optimised_bound(table, p, losses, trust_output=True, inner="exact",
                    alphas=(0.0, 0.25, 0.5, 0.75, 1.0),
                    scales=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
                    tune=0.3, width=12, verbose=False):
    """Minimise the bound over the penalty family. Still a valid upper bound.

    Every member of the family is dual feasible, so the minimum over it bounds
    V* just as each member does -- optimising the penalty is the standard way
    to tighten an information-relaxation bound and costs nothing in validity.

    The parameters are chosen on a held-out slice of the loss samples and the
    figure is reported on the rest, so the number is not the minimum of sampling
    noise. `scale=0` is always in the family, so the result never exceeds the
    heralded bound.
    """
    losses = np.asarray(losses, dtype=bool)
    n_tune = max(1, int(round(tune * len(losses))))
    tune_L, eval_L = losses[:n_tune], losses[n_tune:]
    if len(eval_L) == 0:
        eval_L = losses

    best = None
    for a in alphas:
        for sc in scales:
            if sc == 0.0 and a != alphas[0]:
                continue                     # scale 0 ignores alpha
            v = make_vtilde_blend(p, alpha=a, scale=sc)
            m, _ = bound(table, p, v, tune_L, trust_output=trust_output,
                         inner=inner, width=width)
            if verbose:
                print(f"    alpha={a:.2f} scale={sc:.2f} -> {m:.4f}", flush=True)
            if best is None or m < best[0]:
                best = (m, a, sc)
    _, a, sc = best
    v = make_vtilde_blend(p, alpha=a, scale=sc)
    m, se = bound(table, p, v, eval_L, trust_output=trust_output,
                  inner=inner, width=width)
    return {"bound": m, "se": se, "alpha": a, "scale": sc,
            "tune_value": best[0], "n_eval": len(eval_L)}
