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
V*. Validity needs nothing from Vtilde; only tightness does. It does need the
inner maximisation to range over a path an optimal policy takes, so the relaxed
game must offer every move `exact_optimum` uses -- see "The relaxed game".

Two properties make it checkable rather than merely plausible:

  Vtilde = 0, stop_lambda = 0   the bound is exactly the heralded bound;
  Vtilde = V*, stop_lambda = 1  the bound collapses to V* exactly.

The relaxed game
----------------
It is the game `exact_optimum(..., exact_done=True)` solves, with L revealed:

* an operator is finished once everything in supp \\ anti (target excluded) is
  measured -- under both conventions;
* under trust_output=True a finished state pays 1 and ends;
* under trust_output=False a finished state may *stop*, paying according to
  whether some finished operator's untested anticommutation qubits all survive,
  or *continue measuring*, exactly as the real player may. A finished state
  whose stop is certain (probability 1) ends, as in `exact_optimum`; the inner
  maximum only has to contain one optimal policy's path.

The stop is itself a transition, to a terminal whose Vtilde is
lambda * R (R the realised reward), so its penalty is lambda * (R - E[R | now])
and stopping pays (1 - lambda) R + lambda E[R | now]. Any lambda in [0, 1] is
valid. lambda = 1 is what lets Vtilde = V* collapse the bound (a relaxed player
that sees R before stopping is otherwise paid for information it does not
have); lambda = 0 with Vtilde = 0 is the heralded bound, which is therefore a
valid upper bound under both conventions.

Scope
-----
Once L is fixed every outcome is known, so the inner maximisation is a
deterministic longest-path problem over measurement sequences. Its value at a
state depends on L only through the untouched qubits -- the fate of touched
ones is in the state -- so `exact_bound` keeps one memo keyed by
(state, L restricted to untouched qubits) across every loss pattern, and does
the per-state work (live set, actions, Vtilde of the children) once per state.
That makes it affordable to sum over *all* 2^(n-1) loss patterns with their
probabilities: the bound itself, with no sampling error, in under a minute per
penalty at n = 9. `exact_inner` solves one pattern. `beam_inner` trades
exactness for scale: it is a *lower* bound on the inner maximum, so the result
is an estimate rather than a certificate.
"""

import itertools

import numpy as np

from gcd.unheralded.core import (DEAD, MEAS, MEAS_BASIS, UNTOUCHED, X_, Y_, Z_,
                        OperatorTable, _untested_union, exact_optimum,
                        heralded_success, popcount, sample_losses,
                        union_coverage, union_disjoint)


class Relaxation:
    """The per-sample inner problem: all outcomes known, penalties charged."""

    def __init__(self, table, p, trust_output=True):
        if table.n >= 63:
            raise ValueError("int64 masks; need n < 63")
        t = self.table = table
        self.n, self.p, self.trust_output = t.n, p, trust_output
        bit = (1 << np.arange(t.n, dtype=np.int64))

        # what must be measured: supp \ anti under both conventions, as in
        # exact_optimum; the strict convention charges the anticommutation set
        # through survival at the stop instead (measuring it would kill the
        # operator, see `keep`)
        req = (t.supp & ~t.anti).copy()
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

    def masks(self, state):
        """(live, req, meas_bits, untouched_bits) of a state; all functions of it."""
        live = np.ones(len(self.table), dtype=bool)
        meas = unt = 0
        for q, s in enumerate(state):
            if s == UNTOUCHED:
                unt |= 1 << q
            elif s == DEAD:
                live &= self.kills[q]
            else:
                meas |= 1 << q
                live &= self.keep[(q, MEAS_BASIS[s])]
        touched = ((1 << self.n) - 1) & ~unt
        return live, self.req0 & ~np.int64(touched), meas, unt

    # -- terminal test ---------------------------------------------------
    def finished(self, live, req, meas_bits):
        """None if nothing is finished; 1.0 if the state ends with certain
        success; else (E[R | now], untested masks) for the optional stop."""
        done = live & ((req & ~np.int64(meas_bits)) == 0)
        if not done.any():
            return None
        if self.trust_output:
            return 1.0
        untested = self.antifree[done] & ~np.int64(meas_bits)
        e = float(_untested_union(untested, self.p))
        if e >= 1.0:
            return 1.0
        return e, tuple(int(u) for u in np.unique(untested))

    def stop_value(self, fin, loss_bits, stop_lambda=1.0):
        """What stopping pays in the relaxed game; see the module docstring."""
        if isinstance(fin, float):
            return fin
        e, masks = fin
        r = 1.0 if any((u & loss_bits) == 0 for u in masks) else 0.0
        return stop_lambda * e + (1.0 - stop_lambda) * r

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


class _InnerSolver:
    """Exact inner maxima, shared across loss patterns.

    `value(loss_bits)` is the max over paths of (reward - penalties) with that
    loss pattern. Memo key (state, loss_bits & untouched): the value depends on
    L only through the untouched qubits. Per-state data -- terminal status,
    actions, child penalties -- is computed once per state, and nothing of
    table size is stored, since live and req are functions of the state.
    """

    def __init__(self, rel, vtilde, stop_lambda=1.0):
        self.rel, self.vtilde, self.lam = rel, vtilde, stop_lambda
        self.struct, self.memo = {}, {}
        self.root = tuple([UNTOUCHED] * rel.n)

    def _expand(self, state):
        rel, p = self.rel, self.rel.p
        live, req, meas, unt = rel.masks(state)
        if not live.any():
            return 0.0, unt, ()
        fin = rel.finished(live, req, meas)
        if isinstance(fin, float):
            return fin, unt, ()
        acts = []
        for (q, P) in rel._actions(live, req, meas, unt):
            clear = ~np.int64(1 << q)
            sa = list(state); sa[q] = MEAS[P]; sa = tuple(sa)
            sd = list(state); sd[q] = DEAD;    sd = tuple(sd)
            va = self.vtilde(sa, live & rel.keep[(q, P)], req & clear)
            vd = self.vtilde(sd, live & rel.kills[q], req & clear)
            expected = (1.0 - p) * va + p * vd
            acts.append((1 << q, sa, va - expected, sd, vd - expected))
        return fin, unt, tuple(acts)

    def _go(self, state, lb):
        st = self.struct.get(state)
        if st is None:
            st = self.struct[state] = self._expand(state)
        fin, unt, acts = st
        key = (state, lb & unt)
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        if isinstance(fin, float):
            self.memo[key] = fin
            return fin
        # stopping (if a finished operator allows it) is one option; going on
        # measuring is always another, as it is for the real player
        best = 0.0 if fin is None else self.rel.stop_value(fin, lb, self.lam)
        for bit, sa, pa, sd, pd in acts:
            v = self._go(sd, lb) - pd if lb & bit else self._go(sa, lb) - pa
            if v > best:
                best = v
        self.memo[key] = best
        return best

    def value(self, loss_bits):
        return self._go(self.root, int(loss_bits))


def _loss_bits(loss, n):
    return int((np.asarray(loss, dtype=np.int64) *
                (1 << np.arange(n, dtype=np.int64))).sum())


def exact_inner(rel, loss, vtilde, stop_lambda=1.0):
    """Exact max over paths of (reward - accumulated penalty), for one L.

    Deterministic: with L fixed, attempting q lands or fails by L[q], so this is
    a longest path over states rather than a decision problem under uncertainty.
    For many patterns use `exact_bound`, which shares the work between them.
    """
    return _InnerSolver(rel, vtilde, stop_lambda).value(_loss_bits(loss, rel.n))


def all_loss_patterns(n, p, target=None):
    """Every loss pattern with the target surviving, and its probability."""
    others = [q for q in range(n) if q != target]
    pats, w = [], []
    for bits in itertools.product((0, 1), repeat=len(others)):
        pats.append(sum(1 << q for q, b in zip(others, bits) if b))
        k = sum(bits)
        w.append(p ** k * (1.0 - p) ** (len(others) - k))
    return pats, np.asarray(w)


def exact_bound(rel, vtilde, losses=None, stop_lambda=1.0):
    """The bound E_L[inner max], with one solver shared across patterns.

    losses=None sums over every pattern with the target surviving, weighted by
    its probability: the bound itself, with no sampling error (2^(n-1) patterns;
    the sharing makes that about as cheap as a few dozen samples). Otherwise the
    mean over the given patterns. Returns (value, per-pattern values).
    """
    solver = _InnerSolver(rel, vtilde, stop_lambda)
    if losses is None:
        pats, w = all_loss_patterns(rel.n, rel.p, rel.table.target)
    else:
        pats = [_loss_bits(l, rel.n) for l in np.atleast_2d(losses)]
        w = np.full(len(pats), 1.0 / len(pats))
    vals = np.array([solver.value(lb) for lb in pats])
    return float(np.dot(w, vals)), vals


def beam_inner(rel, loss, vtilde, width=12, max_steps=None, stop_lambda=1.0):
    """Beam search over paths. A *lower* bound on the inner maximum.

    Used where the exact solve cannot run. Because it under-computes the inner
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
    loss_bits = _loss_bits(loss, n)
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
            if not live.any():
                best = max(best, acc)
                continue
            fin = rel.finished(live, req, meas_bits)
            if fin is not None:
                best = max(best, acc + rel.stop_value(fin, loss_bits, stop_lambda))
                if isinstance(fin, float):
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
def _cached(f):
    """Memoise a penalty generator on the state (it depends on nothing else)."""
    memo = {}

    def g(state, live, req):
        v = memo.get(state)
        if v is None:
            v = memo[state] = f(state, live, req)
        return v
    return g


def vtilde_zero(state, live, req):
    """No penalty: with stop_lambda=0 the bound is the heralded bound."""
    return 0.0


def make_vtilde_exact(values, default=0.0):
    """The true optimal value function, from
    `exact_optimum(return_values=True, exact_done=True)`."""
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


def make_vtilde_cov(p, scale=1.0, m=16, scan=128):
    """`union_coverage` of the live operators: survival of the pool, scored for
    length and variety, as the rollout value policies use it. Cached per state."""
    def f(state, live, req):
        if not live.any():
            return 0.0
        return float(min(1.0, scale * union_coverage(req[live], p, m, scan)))
    return _cached(f)


def make_vtilde_cov1(rel, scale=1.0, m=16, scan=128):
    """One-step lookahead on the coverage value: the best action's expected
    coverage after it, (1-p) cov(alive) + p cov(dead). A state with a finished
    operator is scored by coverage itself. The tightest generator we have:
    with trust_output=True it closes 84-87% of the heralded-to-optimum gap at
    n=7 and 18-41% at n=9. Cached per state."""
    p = rel.p

    def cov(live, req):
        if not live.any():
            return 0.0
        return union_coverage(req[live], p, m, scan)

    def f(state, live, req):
        if not live.any():
            return 0.0
        meas = unt = 0
        for q, st in enumerate(state):
            if st == UNTOUCHED:
                unt |= 1 << q
            elif st != DEAD:
                meas |= 1 << q
        if (live & ((req & ~np.int64(meas)) == 0)).any():
            v = cov(live, req)
        else:
            v = 0.0
            for (q, P) in rel._actions(live, req, meas, unt):
                clear = ~np.int64(1 << q)
                v = max(v, (1 - p) * cov(live & rel.keep[(q, P)], req & clear)
                        + p * cov(live & rel.kills[q], req & clear))
        return float(min(1.0, scale * v))
    return _cached(f)


def bound(table, p, vtilde, losses=None, trust_output=True, inner="exact",
          width=12, stop_lambda=1.0):
    """The information-relaxation bound for one penalty generator.

    losses=None (exact inner only): the exact bound over all loss patterns, with
    standard error 0. Otherwise a Monte-Carlo estimate over `losses`.
    Returns (value, standard error).
    """
    rel = Relaxation(table, p, trust_output=trust_output)
    if inner == "exact":
        m, vals = exact_bound(rel, vtilde, losses, stop_lambda=stop_lambda)
        if losses is None:
            return m, 0.0
    else:
        if losses is None:
            raise ValueError("the beam estimate needs sampled losses")
        vals = np.array([beam_inner(rel, l, vtilde, width=width,
                                    stop_lambda=stop_lambda) for l in losses])
        m = float(vals.mean())
    return m, float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0


def _family(table, p, trust_output, family, scales, alphas):
    """(label, factory) pairs; factories build a fresh (cached) generator."""
    if family == "blend":
        return [(f"blend a={a} s={s}", lambda a=a, s=s: make_vtilde_blend(p, a, s))
                for a in alphas for s in scales if s > 0]
    if family == "cov":
        return [(f"cov s={s}", lambda s=s: make_vtilde_cov(p, s)) for s in scales]
    if family == "cov1":
        rel = Relaxation(table, p, trust_output=trust_output)
        return [(f"cov1 s={s}", lambda s=s: make_vtilde_cov1(rel, s)) for s in scales]
    raise ValueError(f"unknown family {family!r}")


def optimised_bound(table, p, losses=None, trust_output=True, inner="exact",
                    family="cov1", scales=(0.75, 1.0, 1.25),
                    alphas=(0.0, 0.25, 0.5, 0.75, 1.0), stop_lambdas=None,
                    tune=0.3, width=12, verbose=False):
    """Minimise the bound over a penalty family. Still a valid upper bound.

    Every member of the family is dual feasible, so the minimum over it bounds
    V* just as each member does -- optimising the penalty is the standard way
    to tighten an information-relaxation bound and costs nothing in validity.
    The heralded member (Vtilde = 0, stop_lambda = 0) is always included, so
    the result never exceeds the heralded bound.

    losses=None (the default, exact inner only): every member is evaluated
    exactly over all loss patterns, so the minimum is taken directly and there
    is nothing to tune. With sampled losses the member is chosen on a held-out
    slice and the figure reported on the rest, so the number is not the minimum
    of sampling noise.

    stop_lambdas: the stop-penalty weights tried with each member; default
    (1.0,) under trust_output=True (where there is no optional stop) and
    (0.0, 1.0) otherwise.
    """
    if stop_lambdas is None:
        stop_lambdas = (1.0,) if trust_output else (0.0, 1.0)
    members = [("heralded (V=0)", lambda: vtilde_zero, 0.0)]
    members += [(f"{lab}, lambda={lam}", fac, lam)
                for lab, fac in _family(table, p, trust_output, family, scales, alphas)
                for lam in stop_lambdas]

    if losses is None:
        if inner != "exact":
            raise ValueError("losses=None needs the exact inner solve")
        tune_L = eval_L = None
    else:
        losses = np.asarray(losses, dtype=bool)
        n_tune = max(1, int(round(tune * len(losses))))
        tune_L, eval_L = losses[:n_tune], losses[n_tune:]
        if len(eval_L) == 0:
            eval_L = losses

    scored = []
    for lab, fac, lam in members:
        m, se = bound(table, p, fac(), tune_L, trust_output=trust_output,
                      inner=inner, width=width, stop_lambda=lam)
        if verbose:
            print(f"    {lab:32s} -> {m:.4f}", flush=True)
        scored.append((m, se, lab, fac, lam))
    m, se, lab, fac, lam = min(scored, key=lambda z: z[0])
    if losses is not None:
        m, se = bound(table, p, fac(), eval_L, trust_output=trust_output,
                      inner=inner, width=width, stop_lambda=lam)
    return {"bound": m, "se": se, "member": lab, "stop_lambda": lam,
            "all": {z[2]: z[0] for z in scored},
            "n_eval": None if losses is None else len(eval_L)}
