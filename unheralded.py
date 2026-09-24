"""Choosing the next measurement under unheralded loss.

`measurement_sequence` already models unheralded loss in the sense that matters:
`loss_prob` is the probability that a measurement *attempt* fails, so a qubit's
status is discovered only by trying to measure it. What is missing is the
policy. `_pick` offers `first`, `last` and `random` -- arbitrary orderings of the
current minimal operator's support -- and the basis is whatever that one
operator happened to carry.

This module supplies a policy that optimises for the thing we actually care
about, the probability that the sequence completes, plus the two reference
points needed to say whether it is any good.

Why this is an MDP and not a POMDP
----------------------------------
Let the state be $(M, D)$: the single-qubit measurements that succeeded, and the
qubits discovered dead. Untouched qubits are each still lost with probability
$p$. Because an attempt reveals the status of its own qubit and nothing else,
and because the Pauli *outcomes* never enter C1--C4 (`run_measurement_sequence`
tracks measured/lost and not the eigenvalues), the posterior over the untouched
qubits stays i.i.d. and the belief is fully summarised by the constraint set.

So there is no belief to propagate. The problem is a finite MDP over $(M, D)$
with Bernoulli transitions, which is what makes both exact solution on small
codes and cheap rollouts on large ones possible.

What the policy optimises
-------------------------
For a single pair $(x,z)$ with remaining measurable support $S$, the protocol
following it completes iff every qubit of $S$ is alive, so
$\\Pr = (1-p)^{|S \\cap U|}$. Minimising $|S|$ maximises exactly this -- which is
why the existing min-support protocol is sensible -- but it is the optimum only
for a policy that commits to one operator and never reroutes. The protocol does
reroute, so the quantity to maximise is the probability that *some* reachable
operator survives, and that rewards a diversity of escape routes rather than the
shortness of any one of them.

With an operator table $\\Omega$ (complete for small codes, a pool for large
ones) the value of a state is estimated as

    V(M, D) = Pr[ exists w in Omega compatible with (M, D)
                  whose remaining measurable support is entirely alive ]

and the next measurement is scored by one-step lookahead over the two things
that can happen:

    score(q, P) = (1-p) * V(M + {P_q}, D) + p * V(M, D + {q}).

Because V is evaluated *after* the observation, this already values information:
the split lets the policy plan differently in each branch, which is the whole
point of the unheralded setting.

Compatibility is a per-qubit test, not a symplectic product. A single-qubit
measurement of $P$ at $q$ commutes with a Pauli iff that Pauli is $I$ or $P$ at
$q$, and both halves of the pair must commute, so

    w is compatible with (q, P)  <=>  q not in anti(w) and basis(w, q) in {I, P},

where `basis(w, q)` is the single-qubit Pauli the pair carries at $q$ -- well
defined off the anticommutation set, where the two halves commute and so are
equal or one is the identity.

Reference points
----------------
  exact      `exact_optimum` solves the MDP by backward induction over the
             complete operator set. This is *the* optimal strategy, so it bounds
             every policy, and it is what the small-instance benchmark compares
             against.
  heralded   `heralded_success` asks whether any operator avoids the true loss
             pattern. Knowing the pattern up front you would simply pick such an
             operator and measure it out, every attempt succeeding by
             construction, so this is the success probability with full
             foreknowledge -- an upper bound on anything unheralded, and the
             reference for instances too large to solve exactly.

Trials use common random numbers: one full loss vector is drawn per trial and
every policy on that trial sees the same one, so differences are not sampling
noise. The target qubit is taken to survive, matching
`measurement_sequence`'s assumption; `trust_output=False` instead charges
$(1-p)$ per untested anticommutation qubit (see the caveat at the bottom).
"""

import contextlib
import io
import itertools
import time
from functools import lru_cache

import numpy as np

import tableau as ta
import stabiliser_code as sc
from generalised_spf import generalised_spf_logical, gspf_ilp

I_, X_, Z_, Y_ = 0, 1, 2, 3
PAULI_NAME = {0: "I", 1: "X", 2: "Z", 3: "Y"}

# state codes, one per qubit
UNTOUCHED, DEAD = 0, 1
MEAS = {X_: 2, Z_: 3, Y_: 4}            # measured in that basis
MEAS_BASIS = {2: X_, 3: Z_, 4: Y_}


def pauli_codes(v, n):
    """Per-qubit Pauli of a symplectic vector: 0=I, 1=X, 2=Z, 3=Y."""
    v = np.asarray(ta.to_gf2_tableau(np.asarray(v).ravel())).ravel().astype(np.uint8)
    return (v[:n] + 2 * v[n:]).astype(np.uint8)


# --------------------------------------------------------------------------
# Operator tables
# --------------------------------------------------------------------------
class OperatorTable:
    """g-SPF pairs plus the per-qubit data the policies need.

    supp  (K, n) bool   qubits the pair acts on
    anti  (K, n) bool    qubits where the two halves anticommute
    basis (K, n) uint8   the single-qubit Pauli carried there (0 off the support,
                         meaningless on `anti`, where the halves disagree)
    """

    def __init__(self, xs, zs, n, g, target_qubit=None):
        xs = np.atleast_2d(np.asarray(xs, dtype=np.uint8))
        zs = np.atleast_2d(np.asarray(zs, dtype=np.uint8))
        self.n, self.g, self.target = n, g, target_qubit
        self.xs, self.zs = xs, zs

        px = (xs[:, :n] + 2 * xs[:, n:]).astype(np.uint8)
        pz = (zs[:, :n] + 2 * zs[:, n:]).astype(np.uint8)
        self.anti = ((xs[:, :n] & zs[:, n:]) ^ (xs[:, n:] & zs[:, :n])).astype(bool)
        self.supp = ((px != 0) | (pz != 0))
        # off `anti` the halves commute, so one is I or they agree: max picks it
        self.basis = np.maximum(px, pz).astype(np.uint8)
        self.weights = self.supp.sum(axis=1).astype(np.int64)

    def __len__(self):
        return int(self.supp.shape[0])

    def copy(self):
        """An independent table. A refreshing policy mutates the one it is
        given, so each trial needs its own or discoveries leak between them."""
        return OperatorTable(self.xs.copy(), self.zs.copy(), self.n, self.g,
                             self.target)

    def extend(self, xs, zs):
        """Append operators found later, in place. Returns how many were new.

        A policy that re-solves mid-sequence has to hand its discoveries to the
        object the simulation itself reads, or the new operators exist only
        inside the policy and never count towards completion. Supports already
        present are dropped: they are the same state to every consumer here.
        """
        xs = np.atleast_2d(np.asarray(xs, dtype=np.uint8))
        zs = np.atleast_2d(np.asarray(zs, dtype=np.uint8))
        if xs.shape[0] == 0:
            return 0
        n = self.n
        keys = {row.tobytes() for row in self.supp}
        take = []
        for i in range(xs.shape[0]):
            m = ((xs[i, :n] | xs[i, n:] | zs[i, :n] | zs[i, n:]) != 0)
            k = m.tobytes()
            if k not in keys:
                keys.add(k)
                take.append(i)
        if not take:
            return 0
        self.__init__(np.vstack([self.xs, xs[take]]),
                      np.vstack([self.zs, zs[take]]), n, self.g, self.target)
        return len(take)

    # -- compatibility with a state -------------------------------------
    def compatible(self, measured, dead_mask):
        """Boolean mask over operators still usable at state (measured, dead)."""
        ok = ~(self.supp & dead_mask).any(axis=1)
        for q, P in measured.items():
            ok &= ~self.anti[:, q] & ((self.basis[:, q] == 0) |
                                      (self.basis[:, q] == P))
        return ok

    def remaining(self, measured_mask):
        """(K, n) bool: support still needing a measurement.

        Already-measured qubits are known alive and are never re-measured, and
        the anticommutation set is where the encoded qubit lives, so neither
        counts.
        """
        rem = self.supp & ~self.anti & ~measured_mask
        if self.target is not None:
            rem = rem.copy()
            rem[:, self.target] = False
        return rem

    # -- constructors ---------------------------------------------------
    @classmethod
    def enumerate_all(cls, tableau, g, target_qubit=None, logical_qubit=0,
                      max_rank=10):
        """Every g-SPF pair for the code. Exact, and exponential: 4^R pairs."""
        T = ta.to_gf2_tableau(tableau)
        n = T.shape[1] // 2
        T2, xlog, zlog = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
        T2 = np.asarray(T2, dtype=np.uint8)
        x0 = np.asarray(ta.to_gf2_tableau(xlog)).ravel().astype(np.uint8)
        z0 = np.asarray(ta.to_gf2_tableau(zlog)).ravel().astype(np.uint8)
        R = T2.shape[0]
        if R > max_rank:
            raise ValueError(f"rank {R} too large to enumerate (4^{R} pairs); "
                             "use OperatorTable.from_pool")

        B = ((np.arange(1 << R)[:, None] >> np.arange(R)) & 1).astype(np.uint8)
        Xs = (x0[None, :] ^ ((B @ T2) % 2)).astype(np.uint8)
        Zs = (z0[None, :] ^ ((B @ T2) % 2)).astype(np.uint8)

        xx, xz = Xs[:, :n], Xs[:, n:]
        zx, zz = Zs[:, :n], Zs[:, n:]
        anti = ((xx[:, None, :] & zz[None, :, :]) ^
                (xz[:, None, :] & zx[None, :, :]))
        cnt = anti.sum(axis=2)
        ok = (cnt % 2 == 1) & (cnt <= g)          # C4: odd, within budget
        if target_qubit is not None:
            ok &= anti[:, :, target_qubit].astype(bool)
        i, j = np.nonzero(ok)
        return cls(Xs[i], Zs[j], n, g, target_qubit)

    @classmethod
    def from_pool(cls, pool, g, target_qubit=None, limit=None):
        """Wrap a `pool_estimate.Pool` (or anything with .xs/.zs)."""
        pool.sort()
        xs, zs = pool.xs, pool.zs
        if limit is not None and xs.shape[0] > limit:
            xs, zs = xs[:limit], zs[:limit]
        return cls(xs, zs, pool.n, g, target_qubit)


# --------------------------------------------------------------------------
# The exact optimum: backward induction over the MDP
# --------------------------------------------------------------------------
def exact_optimum(table, p, trust_output=True, return_values=False):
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


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
class _BasePolicy:
    name = "base"

    def __init__(self, table):
        self.table = table

    def reset(self):
        pass

    def actions(self, measured, dead_mask, live):
        """Distinct (qubit, basis) pairs offered by the live operators.

        Maps each pair to the indices of the operators offering it. Kept to a
        handful of vectorised operations per qubit rather than a loop over
        operators -- at n=49 the table holds ~11k of them and the loop was the
        policy's dominant cost.
        """
        t = self.table
        meas_mask = np.zeros(t.n, dtype=bool)
        for q in measured:
            meas_mask[q] = True
        rem = t.remaining(meas_mask) & ~dead_mask & ~meas_mask & live[:, None]
        out = {}
        for q in np.nonzero(rem.any(axis=0))[0]:
            col = rem[:, q]
            here = t.basis[col, q]
            for P in np.unique(here):
                out[(int(q), int(P))] = np.nonzero(col & (t.basis[:, q] == P))[0]
        return out


class FirstPolicy(_BasePolicy):
    """Lowest-index qubit of the shortest live operator. The repo's default."""
    name = "first"

    def choose(self, measured, dead_mask, live, p):
        acts = self.actions(measured, dead_mask, live)
        if not acts:
            return None
        w = self.table.weights
        return min(acts, key=lambda a: (int(w[acts[a]].min()), a))


class RandomPolicy(_BasePolicy):
    name = "random"

    def __init__(self, table, rng=None):
        super().__init__(table)
        self.rng = np.random.default_rng(rng)

    def choose(self, measured, dead_mask, live, p):
        acts = sorted(self.actions(measured, dead_mask, live))
        if not acts:
            return None
        return acts[self.rng.integers(len(acts))]


class MinSupportPolicy(_BasePolicy):
    """Myopic: follow the operator with the fewest measurements left.

    This is the closest analogue of `run_measurement_sequence`, which re-solves
    for the minimum-support pair at every step and measures inside it.
    """
    name = "min-support"

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        meas_mask = np.zeros(t.n, dtype=bool)
        for q in measured:
            meas_mask[q] = True
        rem = t.remaining(meas_mask) & ~meas_mask
        counts = np.where(live, rem.sum(axis=1), np.iinfo(np.int64).max)
        k = int(np.argmin(counts))
        qs = np.nonzero(rem[k])[0]
        if qs.size == 0:
            return None
        q = int(qs[0])
        return (q, int(t.basis[k, q]))


class LookaheadPolicy(_BasePolicy):
    """One-step lookahead on the operator-survival probability.

    `samples` Monte-Carlo draws estimate the union probability; `cap` keeps only
    the lightest distinct requirement sets, which is where the union's mass sits
    because (1-p)^w decays fast.

    When the requirement sets touch few enough uncertain qubits, V is summed
    over every loss pattern exactly and no sampling happens at all; that made
    the policy exactly optimal on every small instance we could solve. Above
    `exact_below` uncertain qubits it falls back to sampling, and then the draws
    are shared across every candidate action within a decision
    (common random numbers), which matters more than the sample count. Action
    values here differ by ~1e-3 while an independent estimate at a few hundred
    samples has a standard error of ~3e-2, so with per-action draws the argmax
    is essentially noise -- measured, that made this policy *lose* to the myopic
    baseline. Pairing the comparison cancels almost all of that variance.
    """
    name = "lookahead"

    def __init__(self, table, samples=512, cap=256, top_actions=None,
                 exact_below=13, rng=None, trust_output=True):
        super().__init__(table)
        self.samples = samples
        self.cap = cap
        self.top_actions = top_actions
        self.exact_below = exact_below
        self.rng = np.random.default_rng(rng)
        self.trust_output = trust_output

    def _requirements(self, measured, dead_mask):
        """(base, untouched): what each operator still needs, and what is uncertain.

        Computed once per decision. Both branches of an action share it -- the
        measured qubit leaves the untouched set either way -- so an action only
        has to zero one column and swap the operator mask.
        """
        t = self.table
        meas_mask = np.zeros(t.n, dtype=bool)
        for q in measured:
            meas_mask[q] = True
        need = t.remaining(meas_mask)
        if not self.trust_output:
            extra = t.anti & ~meas_mask
            if t.target is not None:
                extra = extra.copy()
                extra[:, t.target] = False
            need = need | extra
        untouched = ~meas_mask & ~dead_mask
        return need & untouched, untouched

    def _union(self, rows, base, p, L=None):
        """Pr[some operator in `rows` has all of its requirements alive]."""
        sel = np.nonzero(rows)[0]
        if sel.size == 0:
            return 0.0
        W = base[sel]
        w = W.sum(axis=1)
        if (w == 0).any():
            return 1.0                       # something is already finishable
        # the union is dominated by the lightest requirement sets, since
        # (1-p)^w decays fast. argpartition rather than sorting or deduplicating:
        # duplicate rows cannot change a union, so uniquing them is pure cost --
        # and np.unique(axis=0) on the full table was the policy's bottleneck.
        if sel.size > self.cap:
            W = W[np.argpartition(w, self.cap)[:self.cap]]

        idx = np.nonzero(W.any(axis=0))[0]
        r = idx.size
        if r == 0:
            return 1.0
        if r <= self.exact_below:
            # few enough uncertain qubits to sum over every loss pattern
            pats = ((np.arange(1 << r)[:, None] >> np.arange(r)) & 1).astype(np.uint8)
            hit = (W[:, idx].astype(np.uint8) @ pats.T) == 0
            k = pats.sum(axis=1)
            probs = (p ** k) * ((1.0 - p) ** (r - k))
            return float(probs[hit.any(axis=0)].sum())

        if L is None:
            L = self.rng.random((self.samples, self.table.n)) < p
        hit = (W[:, idx].astype(np.uint8) @ L[:, idx].astype(np.uint8).T) == 0
        return float(hit.any(axis=0).mean())

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        acts = self.actions(measured, dead_mask, live)
        if not acts:
            return None
        if len(acts) == 1:
            return next(iter(acts))

        # scoring every action gets expensive at n=25 and up, so optionally
        # shortlist on the cheap myopic criterion first -- the lightest operator
        # offering the action -- and spend the lookahead on those
        cand = sorted(acts)
        if self.top_actions is not None and len(cand) > self.top_actions:
            w = t.weights
            cand.sort(key=lambda a: (int(w[acts[a]].min()), a))
            cand = cand[:self.top_actions]

        base, _ = self._requirements(measured, dead_mask)
        # one draw for the whole decision: q leaves the untouched set in both
        # branches, so the same matrix serves every action and both outcomes
        L = self.rng.random((self.samples, t.n)) < p

        best, best_a = -1.0, None
        for (q, P) in cand:
            b = base.copy()
            b[:, q] = False                  # q is settled either way
            # alive: the measurement lands, and every future operator must
            # carry I or P at q
            keep = ~t.anti[:, q] & ((t.basis[:, q] == 0) | (t.basis[:, q] == P))
            v_alive = self._union(live & keep, b, p, L=L)
            # dead: q is unusable, so operators touching it die
            v_dead = self._union(live & ~t.supp[:, q], b, p, L=L)
            v = (1.0 - p) * v_alive + p * v_dead
            if v > best:
                best, best_a = v, (q, P)
        return best_a


# --------------------------------------------------------------------------
# k-step lookahead over outcomes
# --------------------------------------------------------------------------
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


def popcount(x):
    """Vectorised popcount for int64 (n < 63 qubits)."""
    x = np.asarray(x, dtype=np.int64)
    return (_POP16[x & 0xFFFF] + _POP16[(x >> 16) & 0xFFFF]
            + _POP16[(x >> 32) & 0xFFFF] + _POP16[(x >> 48) & 0xFFFF])


def union_exact(req_bits, p, m=12):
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
    """
    if req_bits.size == 0:
        return 0.0
    w = popcount(req_bits)
    if (w == 0).any():
        return 1.0
    m = int(min(m, req_bits.size))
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


class _TreePolicy(_BasePolicy):
    """k-step lookahead branching on outcomes, greedy on actions inside.

    Branching on both actions and outcomes costs (2A)^k -- about 14000 leaves at
    A=12, k=3. Branching only on alive/dead and letting a cheap base policy pick
    the action inside costs 2^k, which is 8. Probability pruning then drops any
    path whose weight falls below `eps`: at p=0.05 only paths with at most one
    death survive, so the tree is O(k) rather than O(2^k) exactly where depth is
    wanted. Where the tree is expensive (high loss) the value function resolves
    well on its own and small k suffices.

    Requirement sets are carried as int64 bitmasks, so descending one level is
    an O(K) mask-and rather than an O(K*n) rebuild.

    Subclasses supply `_terminal` and `sense` (+1 to maximise, -1 to minimise).
    """

    sense = +1

    def __init__(self, table, k=2, eps=0.01, top_actions=10, trust_output=True,
                 base="min-support", all_bases=False):
        super().__init__(table)
        if table.n >= 63:
            raise ValueError("tree policies use int64 masks; need n < 63")
        if base not in ("min-support", "retain"):
            raise ValueError("base must be 'min-support' or 'retain'")
        self.k = k
        self.eps = eps
        self.top_actions = top_actions
        self.trust_output = trust_output
        self.base = base
        self.all_bases = all_bases

        t = table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        req = t.supp & ~t.anti
        if not trust_output:
            req = t.supp.copy()
        req = req.copy()
        if t.target is not None:
            req[:, t.target] = False
        self.req0 = (req.astype(np.int64) * bit).sum(axis=1)
        self.supp_col = {q: t.supp[:, q] for q in range(t.n)}
        self.nodes = 0                      # visited leaves, for cost reporting

    # -- pieces subclasses override --------------------------------------
    def _terminal(self, live, req, p):
        raise NotImplementedError

    def _begin_decision(self, p):
        """Hook run once per decision, before any terminal is evaluated."""
        return None

    # -- the base policy inside the tree ---------------------------------
    def _base_action(self, live, req):
        """The action taken inside the tree. O(K).

        `min-support` follows the operator with fewest remaining measurements
        and takes its lowest qubit -- cheap, but it is the *worst* standalone
        policy at high loss, and rollout is only guaranteed to match its base.
        `retain` keeps the same qubit but picks the basis excluding the least
        live mass: measuring P at q rules out every operator carrying a
        different Pauli there, and that commitment is irreversible.
        """
        if not live.any():
            return None
        w = np.where(live, popcount(req), np.iinfo(np.int64).max)
        k = int(np.argmin(w))
        r = int(req[k])
        if r == 0:
            return None                      # finishable: terminal
        q = (r & -r).bit_length() - 1
        if self.base == "min-support":
            return q, int(self.table.basis[k, q])
        t = self.table
        col, anti = t.basis[:, q], t.anti[:, q]
        best, best_P = -1, int(col[k])
        for P in (X_, Z_, Y_):
            keep = int((live & ~anti & ((col == 0) | (col == P))).sum())
            if keep > best:
                best, best_P = keep, P
        return q, best_P

    def _step(self, live, req, q, P):
        """(live, req) after measuring P at q, and after q turning up dead."""
        t = self.table
        keep = ~t.anti[:, q] & ((t.basis[:, q] == 0) | (t.basis[:, q] == P))
        clear = ~np.int64(1 << q)
        return (live & keep, req & clear), (live & ~self.supp_col[q], req & clear)

    def _tree(self, live, req, p, depth, weight):
        if depth <= 0 or not live.any():
            self.nodes += 1
            return self._terminal(live, req, p)
        a = self._base_action(live, req)
        if a is None:
            self.nodes += 1
            return self._terminal(live, req, p)
        q, P = a
        (la, ra), (ld, rd) = self._step(live, req, q, P)
        v_alive = self._tree(la, ra, p, depth - 1, weight * (1.0 - p))
        if weight * p < self.eps:            # too unlikely to be worth expanding
            self.nodes += 1
            v_dead = self._terminal(ld, rd, p)
        else:
            v_dead = self._tree(ld, rd, p, depth - 1, weight * p)
        return (1.0 - p) * v_alive + p * v_dead

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        acts = self.actions(measured, dead_mask, live)
        if not acts:
            return None
        self._begin_decision(p)
        cand = sorted(acts)
        if self.top_actions is not None and len(cand) > self.top_actions:
            w = t.weights
            cand.sort(key=lambda a: (int(w[acts[a]].min()), a))
            if self.all_bases:
                # shortlist by qubit, then keep every basis of the qubits chosen:
                # truncating mid-qubit can discard the basis that retains the most
                # operators, and that choice is exactly what the commitment costs
                qs, seen = [], set()
                for (q, _P) in cand:
                    if q not in seen:
                        seen.add(q); qs.append(q)
                    if len(qs) >= self.top_actions:
                        break
                cand = [a for a in cand if a[0] in seen]
            else:
                cand = cand[:self.top_actions]
        if len(cand) == 1:
            return cand[0]

        clear = np.int64(0)
        for q in measured:
            clear |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(q))
        req = self.req0 & ~clear

        best, best_a = None, None
        for (q, P) in cand:
            (la, ra), (ld, rd) = self._step(live, req, q, P)
            v = ((1.0 - p) * self._tree(la, ra, p, self.k - 1, 1.0 - p)
                 + p * self._tree(ld, rd, p, self.k - 1, p))
            if best is None or self.sense * v > self.sense * best:
                best, best_a = v, (q, P)
        return best_a


class RolloutPolicy(_TreePolicy):
    """k-step tree with the exact inclusion-exclusion union as terminal value.

    The proposal: no sampling anywhere, so the low-loss regime where the
    Monte-Carlo union goes blind is handled by construction rather than by
    throwing samples at it.
    """

    sense = +1

    def __init__(self, table, k=2, m=12, terminal="ie", scan=256,
                 samples=256, rng=None, **kw):
        super().__init__(table, k=k, **kw)
        if terminal not in ("ie", "disjoint", "cv", "strat"):
            raise ValueError("terminal must be 'ie', 'disjoint', 'cv' or 'strat'")
        self.m = m
        self.terminal = terminal
        self.scan = scan
        self.samples = samples
        self.rng = np.random.default_rng(rng)
        tags = {"ie": "ie", "disjoint": "disj", "cv": "cv", "strat": "strat"}
        self.name = f"roll-{tags[terminal]}-k{k}"
        self._L = None

    def _begin_decision(self, p):
        """One shared loss draw per decision, as elsewhere: the candidate
        actions are compared on the same randomness, which is what keeps the
        argmax from tracking noise."""
        if self.terminal == "cv":
            self._L = _pack_losses(self.rng, self.samples, min(self.table.n, 63), p)

    def _terminal(self, live, req, p):
        if not live.any():
            return 0.0
        r = req[live]
        if self.terminal == "disjoint":
            return union_disjoint(r, p, self.scan)
        if self.terminal == "cv":
            return union_cv(r, p, self.samples, self.scan, rng=self.rng,
                            L=self._L)
        if self.terminal == "strat":
            return union_strat(r, p, self.samples, self.scan, rng=self.rng)
        return union_exact(r, p, self.m)


class KStepLengthPolicy(_TreePolicy):
    """k-step tree scoring the expected *minimal logical support* on the branch.

    `mode="min"` is the natural objective -- keep the shortest surviving logical
    short. `mode="max"` is its deliberate opposite, included as a control: if
    the length signal is what actually drives completion, reversing it should
    hurt, and by roughly the amount minimising helps.

    Each mode assigns a dead end its own worst value -- n for the minimiser, 0
    for the maximiser -- so neither is rewarded for steering into failure and
    the two differ only in how they order surviving branches. Without that the
    maximiser would simply seek dead ends, which would make it a control for
    nothing.
    """

    def __init__(self, table, k=2, mode="min", **kw):
        super().__init__(table, k=k, **kw)
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.mode = mode
        self.sense = -1 if mode == "min" else +1
        self.fail = float(table.n) if mode == "min" else 0.0
        self.name = f"len-{mode}-k{k}"

    def _terminal(self, live, req, p):
        if not live.any():
            return self.fail
        return float(popcount(req[live]).min())


class CountPolicy(_BasePolicy):
    """Vote over the solution space: score a qubit by the operators that want it.

    The table is whatever the ISD search produced -- every low-weight g-SPF pair
    it found. A qubit carried by many live operators is one measurement that
    advances all of them and one loss that kills all of them, so the sign of the
    preference is an empirical question and both directions are provided.

    `weight="count"` is the plain vote: how many live operators require this
    qubit in this basis. `weight="mass"` weights each operator by its own chance
    of finishing, and scores both outcomes of the attempt,

        (1-p) * sum_{survives the basis commitment} (1-p)^{remaining after q}
          + p * sum_{does not touch q}             (1-p)^{remaining},

    which is the disjoint union estimate of the next state's value. It is not a
    probability -- overlapping operators are counted twice -- but as a ranking
    it demotes qubits wanted only by operators that are far from done, and it
    charges for the operators a basis commitment kills. Cost is O(A*K) per
    decision with no tree and no sampling, so it is the cheapest of the
    pool-aware policies.
    """

    def __init__(self, table, mode="max", weight="count", trust_output=True,
                 top_actions=None):
        super().__init__(table)
        if table.n >= 63:
            raise ValueError("int64 masks; need n < 63")
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        if weight not in ("count", "mass"):
            raise ValueError("weight must be 'count' or 'mass'")
        self.mode, self.weight = mode, weight
        self.sense = +1 if mode == "max" else -1
        self.top_actions = top_actions
        self.trust_output = trust_output
        self._build()
        self.name = f"count-{weight}-{mode}"

    def _build(self):
        """Derived masks. Re-run whenever the table gains operators."""
        t = self.table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        req = t.supp & ~t.anti
        if not self.trust_output:
            req = t.supp.copy()
        req = req.copy()
        if t.target is not None:
            req[:, t.target] = False
        self.req0 = (req.astype(np.int64) * bit).sum(axis=1)
        self.supp_col = {q: t.supp[:, q] for q in range(t.n)}
        self._size = len(t)

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        acts = self.actions(measured, dead_mask, live)
        if not acts:
            return None
        cand = sorted(acts)
        if self.top_actions is not None and len(cand) > self.top_actions:
            w = t.weights
            cand.sort(key=lambda a: (int(w[acts[a]].min()), a))
            cand = cand[:self.top_actions]
        if len(cand) == 1:
            return cand[0]

        if self.weight == "count":
            return max(cand, key=lambda a: (self.sense * len(acts[a]),
                                            -a[0], -a[1]))

        clear = np.int64(0)
        for q in measured:
            clear |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(q))
        req = self.req0 & ~clear
        pw = np.where(live, (1.0 - p) ** popcount(req), 0.0)
        # the loss branch is the same for every basis at a qubit, so cache it
        dead_val = {}

        best, best_a = None, None
        for (q, P) in cand:
            keep = (live & ~t.anti[:, q] &
                    ((t.basis[:, q] == 0) | (t.basis[:, q] == P)))
            wants = keep & (((req >> np.int64(q)) & 1) != 0)
            alive = (pw[wants].sum() / (1.0 - p) if p < 1.0 else 0.0) \
                + pw[keep & ~wants].sum()
            if q not in dead_val:
                dead_val[q] = pw[live & ~self.supp_col[q]].sum()
            v = (1.0 - p) * alive + p * dead_val[q]
            key = self.sense * v
            if best is None or key > best:
                best, best_a = key, (q, P)
        return best_a


def residual_pool(tableau, g, seed_x, seed_z, measured, dead, n,
                  target_qubit=None, budget=0.05, swaps=4, rng=None,
                  logical_qubit=0):
    """Harvest fresh g-SPF pairs on the code that is *left*, mid-sequence.

    The pool a policy starts with is built once, on the intact code, and it
    decays: every loss kills the operators through that qubit and every basis
    commitment kills those carrying a different Pauli, so by the time the
    decision is hard the surviving table is a biased remnant of what the search
    found before any of it happened. Re-running the search on the residual code
    -- lost qubits punctured out, recorded measurements imposed as commutation
    constraints -- generates operators that are short *given the damage*, which
    is a different and generally better set.

    The seed is an operator already live in the table rather than a fresh ILP
    solve: it is feasible under exactly these constraints by construction, and
    it costs nothing, which matters when this runs inside every trial.

    Returns (xs, zs) in full coordinates, possibly empty.
    """
    from isd import reduce_problem, commuting_generators
    from canteaut_chabaud import _cc_loop
    from pool_estimate import Pool
    from measurement_sequence import single_qubit_measurement

    red = reduce_problem(tableau, list(dead), logical_qubit=logical_qubit)
    if red is None:
        return np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8)
    T_red, _x, _z, indices = red
    keep = np.concatenate([indices, indices + n])

    target_reduced = None
    if target_qubit is not None:
        if target_qubit not in indices:
            return np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8)
        target_reduced = int(np.where(indices == target_qubit)[0][0])

    rows = T_red
    if measured:
        meas = [np.asarray(single_qubit_measurement((P & 1, P >> 1), q, n),
                           dtype=np.uint8) for q, P in measured.items()]
        rows = commuting_generators(T_red, [m[keep] for m in meas])
    if rows.shape[0] == 0:
        return np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8)

    pool = Pool(n=n)
    _cc_loop(rows, np.asarray(seed_x, np.uint8).ravel()[keep],
             np.asarray(seed_z, np.uint8).ravel()[keep], g,
             target=target_reduced, budget=budget, swaps=swaps, rng=rng,
             pool=pool, indices=indices, n_full=n)
    pool.sort()
    if len(pool) == 0:
        return np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8)
    return pool.xs, pool.zs


class RefreshPolicy(CountPolicy):
    """`CountPolicy` that re-runs the ISD search when its table wears out.

    The trigger is the state of the table, not the clock: a refresh fires when
    the live operators fall below `min_live`, or below `min_frac` of what the
    table started with, and at most `max_refresh` times per sequence. Refreshing
    on a healthy table buys nothing and costs a search, and at low loss rates it
    never fires at all.

    New operators are pushed into the shared `OperatorTable`, so the simulation
    can complete on one of them; the vote is then taken over the refreshed set.
    """

    def __init__(self, table, tableau, g=3, budget=0.05, min_live=40,
                 min_frac=0.25, max_refresh=4, max_rescue=2, swaps=4, rng=None,
                 logical_qubit=0, **kw):
        super().__init__(table, **kw)
        self.tableau = tableau
        self.g = g
        self.budget = budget
        self.min_live = min_live
        self.min_frac = min_frac
        self.max_refresh = max_refresh
        self.swaps = swaps
        self.rng = np.random.default_rng(rng)
        self.logical_qubit = logical_qubit
        self.start_size = len(table)
        self.max_rescue = max_rescue
        self.refreshes = self.rescues = self.added = 0
        self.refresh_time = 0.0
        self.name = f"refresh-{self.weight}-{self.mode}"

    def reset(self):
        """Start a new sequence: the budgets are per sequence, not per run."""
        self.refreshes = self.rescues = 0

    def rescue(self, measured, dead_mask):
        """Called when the table has no live operator left. Returns True if a
        search on the residual code found one, so the sequence can continue.

        This is where re-solving pays most: the pool being empty says only that
        the pool is empty. A seed has to come from the solver here, since there
        is no live operator to start from, so this costs an ILP solve and is
        strictly rationed by `max_rescue`.
        """
        if self.rescues >= self.max_rescue:
            return False
        from canteaut_chabaud import cc_shortest_logical
        from measurement_sequence import single_qubit_measurement
        t = self.table
        dead = np.nonzero(dead_mask)[0].tolist()
        meas = [single_qubit_measurement((P & 1, P >> 1), q, t.n)
                for q, P in measured.items()]
        t0 = time.perf_counter()
        self.rescues += 1
        try:
            r = cc_shortest_logical(self.tableau, dead, self.g,
                                    target_qubit=t.target, measurements=meas,
                                    budget=self.budget, swaps=self.swaps,
                                    rng=self.rng, logical_qubit=self.logical_qubit)
        except Exception:
            self.refresh_time += time.perf_counter() - t0
            return False
        if not r["success"]:
            self.refresh_time += time.perf_counter() - t0
            return False
        added = t.extend(r["x"][None, :], r["z"][None, :])
        if added:
            xs, zs = residual_pool(self.tableau, self.g, r["x"], r["z"], measured,
                                   dead, t.n, target_qubit=t.target,
                                   budget=self.budget, swaps=self.swaps,
                                   rng=self.rng, logical_qubit=self.logical_qubit)
            added += t.extend(xs, zs)
            self._build()
        self.added += added
        self.refresh_time += time.perf_counter() - t0
        return bool(added)

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        n_live = int(live.sum())
        floor = max(self.min_live, self.min_frac * self.start_size)
        if n_live and n_live < floor and self.refreshes < self.max_refresh:
            k = int(np.argmax(np.where(live, -t.weights, -np.inf)))
            t0 = time.perf_counter()
            xs, zs = residual_pool(self.tableau, self.g, t.xs[k], t.zs[k],
                                   measured, np.nonzero(dead_mask)[0].tolist(),
                                   t.n, target_qubit=t.target,
                                   budget=self.budget, swaps=self.swaps,
                                   rng=self.rng, logical_qubit=self.logical_qubit)
            self.refresh_time += time.perf_counter() - t0
            self.refreshes += 1
            added = t.extend(xs, zs)
            self.added += added
            if added:
                self._build()
                live = t.compatible(measured, dead_mask)
                if not live.any():
                    return None
        elif len(t) != self._size:
            self._build()
        return super().choose(measured, dead_mask, live, p)


class ExactPolicy(_BasePolicy):
    """Plays the precomputed optimal action. Small instances only."""
    name = "optimal"

    def __init__(self, table, policy_map):
        super().__init__(table)
        self.map = policy_map

    def choose(self, measured, dead_mask, live, p):
        state = [UNTOUCHED] * self.table.n
        for q, P in measured.items():
            state[q] = MEAS[P]
        for q in np.nonzero(dead_mask)[0]:
            state[int(q)] = DEAD
        a = self.map.get(tuple(state))
        if a is not None:
            return a
        acts = self.actions(measured, dead_mask, live)
        return min(acts) if acts else None


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
def run_trial(table, policy, loss_vector, p, max_steps=None, trust_output=True,
              rng=None):
    """One sequence. Returns a dict with `success` and the step count.

    `loss_vector` is the ground truth, drawn once per trial so that every policy
    sees the same losses (common random numbers). A qubit's entry is revealed
    only when the policy attempts to measure it.
    """
    n = table.n
    rng = np.random.default_rng(rng)
    loss = np.asarray(loss_vector, dtype=bool)
    measured, dead_mask = {}, np.zeros(n, dtype=bool)
    steps = 0
    max_steps = n if max_steps is None else max_steps

    while True:
        live = table.compatible(measured, dead_mask)
        if not live.any():
            # the table is exhausted, which is not the same as the code being
            # dead: a search on the residual code may still find a logical the
            # pool never held. Policies that can do that expose `rescue`.
            rescue = getattr(policy, "rescue", None)
            if rescue is not None and rescue(measured, dead_mask):
                live = table.compatible(measured, dead_mask)
            if not live.any():
                return {"success": False, "steps": steps, "reason": "no operator",
                        "measured": measured,
                        "dead": np.nonzero(dead_mask)[0].tolist()}

        meas_mask = np.zeros(n, dtype=bool)
        for q in measured:
            meas_mask[q] = True
        rem = (table.remaining(meas_mask) & ~meas_mask)[live]
        done = ~rem.any(axis=1)
        if done.any():
            ok = True
            if not trust_output:
                # the anticommutation set is never measured, so never tested:
                # whether the run really succeeded depends on ground truth the
                # policy could not have seen. Take the best finishable operator.
                idx = np.nonzero(live)[0][np.nonzero(done)[0]]
                ok = False
                for k in sorted(idx, key=lambda k: int(table.anti[k].sum())):
                    need = table.anti[k] & ~meas_mask
                    if table.target is not None:
                        need = need.copy(); need[table.target] = False
                    if not (need & loss).any():
                        ok = True
                        break
            return {"success": bool(ok), "steps": steps, "reason": "complete",
                    "measured": measured, "dead": np.nonzero(dead_mask)[0].tolist()}

        if steps >= max_steps:
            return {"success": False, "steps": steps, "reason": "max steps",
                    "measured": measured, "dead": np.nonzero(dead_mask)[0].tolist()}

        a = policy.choose(measured, dead_mask, live, p)
        if a is None:
            return {"success": False, "steps": steps, "reason": "no action",
                    "measured": measured, "dead": np.nonzero(dead_mask)[0].tolist()}
        q, P = a
        steps += 1
        if loss[q]:
            dead_mask[q] = True            # no click: discovered lost
        else:
            measured[q] = P


def heralded_success(table, loss_vector, trust_output=True):
    """Would a policy told the loss pattern up front succeed? *Table-relative.*

    Knowing L you pick an operator whose measurements all land and measure it
    out, every attempt succeeding by construction, so this is exactly "some
    operator's requirement set avoids L". It upper-bounds any unheralded policy
    confined to this table, which has to discover L one qubit at a time.

    This is a lookup, so on a table built with `OperatorTable.from_pool` it
    answers a question about the *pool*, not about the code: the pool can miss
    operators the code has and never invent one, so the figure is one-sidedly
    low. At surface d=7, p=0.30 a 1500-operator pool reads 0.6400 where the code
    admits 0.7500. Use `heralded_ilp` for the metric and keep this for the
    exhaustive tables `enumerate_all` builds, where the two coincide exactly.

    The requirement set must match what the simulation actually tests. With
    `trust_output` the anticommutation set is never measured and so never
    tested, and a loss there cannot fail the run; without it every qubit of the
    support has to survive. Getting this wrong makes the "bound" smaller than
    the exact optimum it is supposed to bound.
    """
    loss = np.asarray(loss_vector, dtype=bool)
    no_meas = np.zeros(table.n, dtype=bool)
    need = table.remaining(no_meas)
    if not trust_output:
        need = need | table.supp
        if table.target is not None:
            need = need.copy()
            need[:, table.target] = False
    return bool((~(need & loss).any(axis=1)).any())


def heralded_ilp(tableau, loss_vector, g, target_qubit=None, trust_output=True,
                 max_time=60, logical_qubit=0):
    """The heralded reference, solved rather than looked up.

    Asks the code, not a pool: does *any* g-SPF pair survive this loss pattern?
    Under `trust_output=False` that is the ordinary g-SPF feasibility problem
    with the lost qubits eliminated. Under `trust_output=True` a loss inside the
    anticommutation set is never discovered, so support there is allowed and the
    lost qubits go into the model with that weaker constraint instead.

    Costs one CP-SAT solve, around 0.06 s at n=25 and 0.18 s at n=49 with
    `minimise_support=False`, which is the feasibility regime rather than the
    minimisation one.
    """
    loss = np.asarray(loss_vector, dtype=bool)
    lost = np.flatnonzero(loss).tolist()
    if target_qubit is not None and loss[target_qubit]:
        return False                      # the encoded qubit itself is gone
    if not lost:
        return True
    if not trust_output:
        with contextlib.redirect_stdout(io.StringIO()):
            res, _early, _t = generalised_spf_logical(
                tableau, [], lost, g, target_qubit=target_qubit,
                minimise_support=False, max_time=max_time,
                logical_qubit=logical_qubit)
        return bool(res["success"])

    T = ta.to_gf2_tableau(tableau)
    T2, xlog, zlog = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
    xlog = np.asarray(ta.to_gf2_tableau(xlog)).ravel().astype(int).tolist()
    zlog = np.asarray(ta.to_gf2_tableau(zlog)).ravel().astype(int).tolist()
    with contextlib.redirect_stdout(io.StringIO()):
        res = gspf_ilp(T2, xlog, zlog, [], lost, g, target_qubit=target_qubit,
                       max_time=max_time, minimise_support=False,
                       lost_in_anti_ok=True)
    return bool(res["success"])


def sample_losses(n, p, trials, target_qubit=None, rng=None):
    """Ground-truth loss vectors, one per trial. The target is taken to survive."""
    rng = np.random.default_rng(rng)
    L = rng.random((trials, n)) < p
    if target_qubit is not None:
        L[:, target_qubit] = False
    return L


if __name__ == "__main__":
    import itertools
    import networkx as nx
    from spf_graphs import crazy_graph

    def _graph_T(graph):
        adj = (np.asarray(graph, dtype=np.uint16) if not hasattr(graph, "nodes")
               else nx.to_numpy_array(graph, nodelist=sorted(graph.nodes()),
                                      dtype=np.uint16))
        _, _, T = sc.create_graph_code(adj, code_node=0)
        return np.asarray(ta.to_gf2_tableau(T), dtype=np.uint8)

    def _exhaustive(tab, policy, p):
        """Exact success probability, summing over every loss pattern."""
        others = [q for q in range(tab.n) if q != tab.target]
        tot = 0.0
        for bits in itertools.product([0, 1], repeat=len(others)):
            L = np.zeros(tab.n, dtype=bool)
            for q, b in zip(others, bits):
                L[q] = bool(b)
            w = sum(bits)
            pr = (p ** w) * ((1.0 - p) ** (len(others) - w))
            if policy is None:
                tot += pr * heralded_success(tab, L)
            elif run_trial(tab, policy, L, p)["success"]:
                tot += pr
        return tot

    T = _graph_T(crazy_graph(2, 3))
    n = T.shape[1] // 2
    target = n - 1
    table = OperatorTable.enumerate_all(T, 3, target_qubit=target)
    print(f"crazy_graph(2,3): n={n}, target={target}, "
          f"{len(table)} g-SPF pairs, {2 ** (n - 1)} loss patterns")
    print(f"  {'p':>5} {'heralded':>9} {'OPTIMAL':>9} {'lookahead':>10}"
          f" {'min-support':>12} {'first':>8}")
    for p in (0.05, 0.10, 0.20, 0.30):
        val, _ = exact_optimum(table, p)
        row = [_exhaustive(table, None, p), val,
               _exhaustive(table, LookaheadPolicy(table, rng=0), p),
               _exhaustive(table, MinSupportPolicy(table), p),
               _exhaustive(table, FirstPolicy(table), p)]
        print(f"  {p:5.2f} " + " ".join(
            f"{v:>{w}.5f}" for v, w in zip(row, (9, 9, 10, 12, 8))))
