"""Measurement policies: one-step, tree/rollout, count, importance, refresh,
escalation and pool-quality policies, and pool refresh by residual search."""

import time

import numpy as np

from .tables import DEAD, MEAS, UNTOUCHED, X_, Y_, Z_
from .unions import _pack_losses, popcount, union_coverage, union_cv, union_disjoint, union_exact, union_strat


class _BasePolicy:
    name = "base"
    # an `automorphism.Symmetry`; when set, candidate actions are cut to one per
    # orbit of the symmetries fixing the current state. Exact only on a table
    # closed under the group (`Symmetry.close`).
    symmetry = None

    def __init__(self, table):
        self.table = table

    def reset(self):
        pass

    def candidate_actions(self, measured, dead_mask, live):
        """`actions`, reduced to orbit representatives when a symmetry is set.

        Two actions related by a symmetry that fixes the state are worth the
        same, so scoring one per orbit loses nothing; a shortlist taken over the
        representatives then covers more distinct actions at the same length.
        """
        acts = self.actions(measured, dead_mask, live)
        if self.symmetry is None or len(acts) <= 1:
            return acts
        return self.symmetry.orbit_representatives(acts, measured, dead_mask)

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


def _shortlist(table, acts, top_actions):
    """Candidate actions, cut to the `top_actions` whose lightest offering
    operator is shortest. Sorted by (qubit, basis) when not cut."""
    cand = sorted(acts)
    if top_actions is not None and len(cand) > top_actions:
        w = table.weights
        cand.sort(key=lambda a: (int(w[acts[a]].min()), a))
        cand = cand[:top_actions]
    return cand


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
                 exact_below=13, rng=None, trust_output=True, symmetry=None):
        super().__init__(table)
        self.symmetry = symmetry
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

    sense = +1

    def score(self, measured, dead_mask, live, p, cand=None):
        """(cand, values): the lookahead value of each candidate action.

        `cand=None` scores the policy's own shortlist; a caller combining
        policies can pass its own candidates instead.
        """
        t = self.table
        if cand is None:
            # scoring every action gets expensive at n=25 and up, so optionally
            # shortlist on the cheap myopic criterion first -- the lightest
            # operator offering the action -- and spend the lookahead on those
            acts = self.candidate_actions(measured, dead_mask, live)
            cand = _shortlist(t, acts, self.top_actions)

        base, _ = self._requirements(measured, dead_mask)
        # one draw for the whole decision: q leaves the untouched set in both
        # branches, so the same matrix serves every action and both outcomes
        L = self.rng.random((self.samples, t.n)) < p

        vals = []
        for (q, P) in cand:
            b = base.copy()
            b[:, q] = False                  # q is settled either way
            # alive: the measurement lands, and every future operator must
            # carry I or P at q
            keep = ~t.anti[:, q] & ((t.basis[:, q] == 0) | (t.basis[:, q] == P))
            v_alive = self._union(live & keep, b, p, L=L)
            # dead: q is unusable, so operators touching it die
            v_dead = self._union(live & ~t.supp[:, q], b, p, L=L)
            vals.append((1.0 - p) * v_alive + p * v_dead)
        return cand, np.asarray(vals, dtype=float)

    def choose(self, measured, dead_mask, live, p):
        acts = self.candidate_actions(measured, dead_mask, live)
        if not acts:
            return None
        if len(acts) == 1:
            return next(iter(acts))
        cand, vals = self.score(measured, dead_mask, live, p,
                                cand=_shortlist(self.table, acts, self.top_actions))
        return cand[int(np.argmax(vals))]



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
                 base="min-support", all_bases=False, symmetry=None):
        super().__init__(table)
        self.symmetry = symmetry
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
        self._build()
        self.nodes = 0                      # visited leaves, for cost reporting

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

    def _candidates(self, acts):
        cand = sorted(acts)
        if self.top_actions is not None and len(cand) > self.top_actions:
            w = self.table.weights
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
        return cand

    def _values(self, measured, dead_mask, live, p, cand):
        if len(self.table) != self._size:
            self._build()
        clear = np.int64(0)
        for q in measured:
            clear |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(q))
        req = self.req0 & ~clear

        vals = []
        for (q, P) in cand:
            (la, ra), (ld, rd) = self._step(live, req, q, P)
            vals.append((1.0 - p) * self._tree(la, ra, p, self.k - 1, 1.0 - p)
                        + p * self._tree(ld, rd, p, self.k - 1, p))
        return np.asarray(vals, dtype=float)

    def score(self, measured, dead_mask, live, p, cand=None):
        """(cand, values): the tree value of each candidate action, to be
        maximised if `sense` is +1 and minimised if it is -1.

        `cand=None` scores the policy's own shortlist; a caller combining
        policies can pass its own candidates instead.
        """
        self._begin_decision(p)
        if cand is None:
            cand = self._candidates(self.candidate_actions(measured, dead_mask, live))
        return cand, self._values(measured, dead_mask, live, p, cand)

    def choose(self, measured, dead_mask, live, p):
        acts = self.candidate_actions(measured, dead_mask, live)
        if not acts:
            return None
        self._begin_decision(p)
        cand = self._candidates(acts)
        if len(cand) == 1:
            return cand[0]
        vals = self._values(measured, dead_mask, live, p, cand)
        return cand[int(np.argmax(self.sense * vals))]


class RolloutPolicy(_TreePolicy):
    """k-step tree with the exact inclusion-exclusion union as terminal value.

    The proposal: no sampling anywhere, so the low-loss regime where the
    Monte-Carlo union goes blind is handled by construction rather than by
    throwing samples at it.

    `fill` chooses the m sets the "ie" terminal keeps (see `union_exact`);
    "coverage" adds a "c" to the name, roll-iec-k2.
    """

    sense = +1

    def __init__(self, table, k=2, m=12, terminal="ie", scan=256,
                 samples=256, rng=None, fill="lightest", **kw):
        super().__init__(table, k=k, **kw)
        if terminal not in ("ie", "disjoint", "cv", "strat"):
            raise ValueError("terminal must be 'ie', 'disjoint', 'cv' or 'strat'")
        if fill not in ("lightest", "coverage"):
            raise ValueError("fill must be 'lightest' or 'coverage'")
        self.m = m
        self.fill = fill
        self.terminal = terminal
        self.scan = scan
        self.samples = samples
        self.rng = np.random.default_rng(rng)
        tags = {"ie": "iec" if fill == "coverage" else "ie", "disjoint": "disj",
                "cv": "cv", "strat": "strat"}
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
        return union_exact(r, p, self.m, fill=self.fill)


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
                 top_actions=None, symmetry=None):
        super().__init__(table)
        self.symmetry = symmetry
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

    def score(self, measured, dead_mask, live, p, cand=None):
        """(cand, values): the vote for each candidate action, to be maximised
        if `sense` is +1 and minimised if it is -1.

        `cand=None` scores the policy's own shortlist; a caller combining
        policies can pass its own candidates instead.
        """
        if len(self.table) != self._size:
            self._build()
        acts = self.actions(measured, dead_mask, live)
        if cand is None:
            cand = _shortlist(self.table,
                              self.candidate_actions(measured, dead_mask, live),
                              self.top_actions)
        if self.weight == "count":
            return cand, np.array([len(acts.get(a, ())) for a in cand], dtype=float)
        return cand, self._mass(measured, dead_mask, live, p, cand)

    def choose(self, measured, dead_mask, live, p):
        acts = self.candidate_actions(measured, dead_mask, live)
        if not acts:
            return None
        cand = _shortlist(self.table, acts, self.top_actions)
        if len(cand) == 1:
            return cand[0]

        if self.weight == "count":
            return max(cand, key=lambda a: (self.sense * len(acts[a]),
                                            -a[0], -a[1]))
        vals = self._mass(measured, dead_mask, live, p, cand)
        return cand[int(np.argmax(self.sense * vals))]

    def _mass(self, measured, dead_mask, live, p, cand):
        t = self.table
        clear = np.int64(0)
        for q in measured:
            clear |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(q))
        req = self.req0 & ~clear
        pw = np.where(live, (1.0 - p) ** popcount(req), 0.0)
        # the loss branch is the same for every basis at a qubit, so cache it
        dead_val = {}

        vals = []
        for (q, P) in cand:
            keep = (live & ~t.anti[:, q] &
                    ((t.basis[:, q] == 0) | (t.basis[:, q] == P)))
            wants = keep & (((req >> np.int64(q)) & 1) != 0)
            alive = (pw[wants].sum() / (1.0 - p) if p < 1.0 else 0.0) \
                + pw[keep & ~wants].sum()
            if q not in dead_val:
                dead_val[q] = pw[live & ~self.supp_col[q]].sum()
            vals.append((1.0 - p) * alive + p * dead_val[q])
        return np.asarray(vals, dtype=float)


class ImportancePolicy(_BasePolicy):
    """Measure the qubit whose loss would matter least, judged at the current state.

    The importance of an untouched qubit q is

        I_q = V(q alive) - V(q lost),

    V being the probability that some live operator survives, with q's basis
    left uncommitted in the alive branch. Ranking qubits by it and measuring the
    *least* important first was within 0.0014-0.067 of the exact optimum on the
    d=3 surface code, ahead of every cheap policy; measuring the *most*
    important first lost 12-37 points. Exact importance costs about as much as
    the lookahead, so this class offers cheaper estimates of it:

      count  live operators that die if q is lost
      mass   additive survival mass, sum over operators of (1-p)^{remaining},
             alive minus lost -- first order in the overlaps
      len    (1-p)^L, L the shortest remaining requirement, alive minus lost
      disj   `union_disjoint`, alive minus lost
      ie     `union_exact` over the m lightest, alive minus lost
      mc     Monte-Carlo union over the `cap` lightest, `samples` draws shared
             across every qubit of the decision

    The basis matters as much as the qubit. Among the chosen qubit's bases it
    takes the one maximising `union_disjoint` over the alive branch *with* the
    commitment, whatever the proxy. Choosing it by retained survival mass
    instead, which double-counts overlapping operators, cost 0.25 at d=3,
    p=0.3 even with the exact importance ranking; `union_exact` over the 12 or
    16 lightest cost 0.03. The disjoint family chose exactly as the full union
    did on every d=3 loss rate tested. Every action is scored -- no shortlist
    -- since all proxies are vectorised over the table. `order="max"` measures
    the most important first, as a control.
    """

    def __init__(self, table, proxy="mass", order="min", trust_output=True,
                 m=12, scan=256, samples=256, cap=128, rng=None):
        super().__init__(table)
        if table.n >= 63:
            raise ValueError("int64 masks; need n < 63")
        if proxy not in ("count", "mass", "len", "disj", "ie", "mc"):
            raise ValueError("unknown proxy")
        if order not in ("min", "max"):
            raise ValueError("order must be 'min' or 'max'")
        self.proxy, self.order = proxy, order
        self.sense = -1 if order == "min" else +1
        self.trust_output = trust_output
        self.m, self.scan, self.samples, self.cap = m, scan, samples, cap
        self.rng = np.random.default_rng(rng)
        self.name = f"imp-{proxy}-{order}"
        self._build()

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
        self.supp0 = (t.supp.astype(np.int64) * bit).sum(axis=1)
        self._size = len(t)

    def _union(self, r, p, L):
        if r.size == 0:
            return 0.0
        if self.proxy == "disj":
            return union_disjoint(r, p, self.scan)
        if self.proxy == "ie":
            return union_exact(r, p, self.m)
        w = popcount(r)
        if (w == 0).any():
            return 1.0
        if r.size > self.cap:
            r = r[np.argpartition(w, self.cap)[:self.cap]]
        return float(((r[:, None] & L[None, :]) == 0).any(axis=0).mean())

    def importance(self, measured, dead_mask, live, p, qubits):
        """Estimated I_q for each qubit in `qubits`, at state (measured, dead)."""
        clear = np.int64(0)
        for q in measured:
            clear |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(q))
        r = (self.req0 & ~clear)[live]
        s = self.supp0[live]
        w = (1.0 - p) ** popcount(r)
        L = (_pack_losses(self.rng, self.samples, self.table.n, p)
             if self.proxy == "mc" else None)
        out = []
        for q in qubits:
            b = np.int64(1 << q)
            needs = (r & b) != 0
            touches = (s & b) != 0
            if self.proxy == "count":
                out.append(float(touches.sum()))
            elif self.proxy == "mass":
                out.append(float(w[needs].sum() / (1.0 - p)
                                  + w[touches & ~needs].sum()))
            elif self.proxy == "len":
                la = int(popcount(r & ~b).min()) if r.size else None
                ld = popcount(r[~touches])
                va = 0.0 if la is None else (1.0 - p) ** la
                vd = (1.0 - p) ** int(ld.min()) if ld.size else 0.0
                out.append(va - vd)
            else:
                out.append(self._union(r & ~b, p, L) - self._union(r[~touches], p, L))
        return np.asarray(out, dtype=float)

    def _basis_value(self, measured, dead_mask, live, p, q, P):
        """`union_disjoint` over the alive branch after committing to P at q."""
        t = self.table
        clear = np.int64(1 << q)
        for qq in measured:
            clear |= np.int64(1 << qq)
        for qq in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(qq))
        keep = live & ~t.anti[:, q] & ((t.basis[:, q] == 0) | (t.basis[:, q] == P))
        return union_disjoint((self.req0 & ~clear)[keep], p, self.scan)

    def score(self, measured, dead_mask, live, p, cand=None):
        """(cand, values): the importance of each action's qubit, to be
        minimised (`order="min"`) or maximised. Bases of one qubit share it,
        and a 1e-9 nudge orders them by `_basis_value`."""
        if len(self.table) != self._size:
            self._build()
        if cand is None:
            cand = sorted(self.actions(measured, dead_mask, live))
        if not cand:
            return cand, np.zeros(0)
        qs = sorted({q for q, _ in cand})
        imp = dict(zip(qs, self.importance(measured, dead_mask, live, p, qs)))
        multi = {q for q in qs if sum(a[0] == q for a in cand) > 1}
        vals = []
        for (q, P) in cand:
            nudge = 0.0
            if q in multi:
                nudge = 1.0 - self._basis_value(measured, dead_mask, live, p, q, P)
            vals.append(imp[q] - self.sense * 1e-9 * nudge)
        return cand, np.asarray(vals, dtype=float)

    def choose(self, measured, dead_mask, live, p):
        acts = self.actions(measured, dead_mask, live)
        if not acts:
            return None
        cand = sorted(acts)
        if len(cand) == 1:
            return cand[0]
        if len(self.table) != self._size:
            self._build()
        # rank qubits first; only the winner's bases need the costlier basis value
        qs = sorted({q for q, _ in cand})
        imp = self.sense * self.importance(measured, dead_mask, live, p, qs)
        q = qs[int(np.argmax(imp))]
        bases = [a for a in cand if a[0] == q]
        if len(bases) == 1:
            return bases[0]
        v = [self._basis_value(measured, dead_mask, live, p, q, P) for _, P in bases]
        return bases[int(np.argmax(v))]


def residual_pool(tableau, g, seed_x, seed_z, measured, dead, n,
                  target_qubit=None, budget=0.05, swaps=4, rng=None,
                  logical_qubit=0, iters=None, method="cc", lb_p=2, lb_slack=2,
                  cap=None, cap_rule="light", cap_p=0.2):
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

    method: "cc" (Canteaut-Chabaud, `swaps` swaps per sample) or "lb"
    (Lee-Brickell with p = `lb_p`, keeping pairs within `lb_slack` of the
    lightest; `iters` then counts eliminations). "lb" deduplicates in reduced
    coordinates and lifts once. With `cap`, at most that many pairs are
    returned: the lightest (`cap_rule="light"`) or a greedy pick by marginal
    survival at loss rate `cap_p` (`cap_rule="cov"`, as in `_coverage_pick`).

    Returns (xs, zs) in full coordinates, possibly empty.
    """
    from gcd.sampling.isd import reduce_problem, commuting_generators
    from gcd.sampling.canteaut_chabaud import _cc_loop
    from gcd.sampling.pool_estimate import Pool
    from gcd.unheralded.measurement_sequence import single_qubit_measurement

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

    x0 = np.asarray(seed_x, np.uint8).ravel()[keep]
    z0 = np.asarray(seed_z, np.uint8).ravel()[keep]
    if method == "lb":
        from gcd.sampling.isd import lee_brickell_loop
        found = lee_brickell_loop(rows, x0, z0, g, target=target_reduced, p=lb_p,
                                  slack=lb_slack, budget=budget, iters=iters,
                                  rng=rng)["found"]
        if not found:
            return np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8)
        S = np.array([v[0] for v in found.values()], dtype=np.int64)
        X = np.array([v[1] for v in found.values()], dtype=np.uint8)
        Z = np.array([v[2] for v in found.values()], dtype=np.uint8)
        order = np.argsort(S, kind="stable")
        X, Z, S = X[order], Z[order], S[order]
        if cap is not None and len(X) > cap:
            pick = _cap_pick(X, Z, S, cap, cap_rule, cap_p, target_reduced)
            X, Z = X[pick], Z[pick]
        xs = np.zeros((len(X), 2 * n), np.uint8)
        zs = np.zeros((len(Z), 2 * n), np.uint8)
        xs[:, keep], zs[:, keep] = X, Z           # lift: zeros on the lost qubits
        return xs, zs
    if method != "cc":
        raise ValueError("method must be 'cc' or 'lb'")

    pool = Pool(n=n)
    _cc_loop(rows, x0, z0, g,
             target=target_reduced, budget=budget, iters=iters, swaps=swaps,
             rng=rng, pool=pool, indices=indices, n_full=n)
    pool.sort()
    if len(pool) == 0:
        return np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8)
    if cap is not None and len(pool) > cap:
        return pool.xs[:cap], pool.zs[:cap]
    return pool.xs, pool.zs


def _cap_pick(X, Z, S, cap, rule, p, target, scan=1024):
    """Indices of at most `cap` pairs (rows sorted by support S, lightest first).

    "light" keeps the lightest. "cov" picks greedily by marginal survival
    gain, the factorised gain of `_coverage_pick`, on the joint supports
    (target excluded), over the `scan` lightest candidates.
    """
    if rule == "light":
        return np.arange(cap)
    if rule != "cov":
        raise ValueError("cap_rule must be 'light' or 'cov'")
    m = X.shape[1] // 2
    X, Z = X[:scan], Z[:scan]
    supp = (X[:, :m] | X[:, m:] | Z[:, :m] | Z[:, m:]).astype(bool)
    if target is not None:
        supp[:, target] = False
    packed = np.packbits(supp, axis=1)
    w = supp.sum(axis=1)
    q = 1.0 - p
    gain = q ** w.astype(float)
    picked = []
    for _ in range(cap):
        i = int(np.argmax(gain))
        if gain[i] <= 0.0:
            break
        picked.append(i)
        extra = np.bitwise_count(packed[i] & ~packed).sum(axis=1)
        gain *= 1.0 - q ** extra.astype(float)
        gain[i] = -1.0
    return np.array(sorted(picked), dtype=int)


def _refresh_table(table, tableau, g, measured, dead_mask, live, budget, swaps,
                   rng, logical_qubit, iters=None):
    """Re-run the search on the residual code, seeded from the lightest live
    operator, and push what it finds into `table`. Returns (added, seconds).
    `iters`, when given, replaces the time budget with an iteration count,
    which makes the search reproducible."""
    t = table
    k = int(np.argmax(np.where(live, -t.weights, -np.inf)))
    t0 = time.perf_counter()
    xs, zs = residual_pool(tableau, g, t.xs[k], t.zs[k], measured,
                           np.nonzero(dead_mask)[0].tolist(), t.n,
                           target_qubit=t.target, budget=budget, swaps=swaps,
                           rng=rng, logical_qubit=logical_qubit, iters=iters)
    dt = time.perf_counter() - t0
    return t.extend(xs, zs), dt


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
        from gcd.sampling.canteaut_chabaud import cc_shortest_logical
        from gcd.unheralded.measurement_sequence import single_qubit_measurement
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
            added, dt = _refresh_table(t, self.tableau, self.g, measured,
                                       dead_mask, live, self.budget, self.swaps,
                                       self.rng, self.logical_qubit)
            self.refresh_time += dt
            self.refreshes += 1
            self.added += added
            if added:
                self._build()
                live = t.compatible(measured, dead_mask)
                if not live.any():
                    return None
        elif len(t) != self._size:
            self._build()
        return super().choose(measured, dead_mask, live, p)


class EscalatePolicy(_BasePolicy):
    """Cheap policy first; ask a more expensive one only when the call is close.

    `tiers` is a list of policies ordered cheapest first, all built on the same
    table and the same `trust_output`. The first ranks its own shortlist. An
    action is a *contender* if its score is within `margin` of the best,
    relative to the best's magnitude:

        sense * (v_best - v) <= margin * |v_best|.

    If there is only one contender the cheap answer stands. Otherwise the next
    tier scores the contenders alone (at most `max_contenders`, in the cheap
    ranking's order), re-ranks them, and the test repeats against the tier
    after that. Ties keep the earlier ranking, so a tier that cannot tell the
    contenders apart defers to the one below it. Once a decision escalates, at
    least `min_contenders` actions go up: exact ties between symmetric actions
    are common and would otherwise fill the contender list by themselves.

    Escalation can only refine the cheap ranking's top few. A cheap tier that is
    confidently wrong is not corrected -- on the exhaustive d=3 table
    `mass-max` ranks the lookahead's best action fifth, 19% below its own top,
    so `mass-max` followed by lookahead scores exactly what `mass-max` does.

    Two observations motivate this. The tree and union scores differ between
    actions by ~1e-3 on many decisions and by a lot on the rest, so most
    decisions are not close and do not need the expensive score. And the
    expensive policies are only ever asked to compare a few actions the cheap
    one could not separate, which is far cheaper than scoring their whole
    shortlist.

    `margin` may be a scalar or one value per escalation (len(tiers) - 1).
    Score scales differ between policies -- a length, a probability, a sum of
    weights -- which is why the gap is relative. With `margin=0` only exact ties
    escalate.

    Passing `tableau` turns on re-solving: when the live operators fall below
    `min_live` or `min_frac` of the starting table, the search re-runs on the
    residual code (`residual_pool`), at most `max_refresh` times per sequence,
    and every tier is rebuilt on the extended table. Each trial then needs its
    own `table.copy()`, as for `RefreshPolicy`.
    """

    def __init__(self, table, tiers, margin=0.02, max_contenders=4,
                 min_contenders=2, tableau=None, g=3, budget=0.05, min_live=40, min_frac=0.25,
                 max_refresh=4, swaps=4, rng=None, logical_qubit=0, name=None):
        super().__init__(table)
        if len(tiers) < 2:
            raise ValueError("need at least two tiers")
        for pol in tiers:
            if pol.table is not table:
                raise ValueError("every tier must share the policy's table")
            if not hasattr(pol, "score"):
                raise ValueError(f"{pol.name} does not expose score()")
        self.tiers = list(tiers)
        m = np.broadcast_to(np.asarray(margin, dtype=float), (len(tiers) - 1,))
        self.margins = [float(x) for x in m]
        self.max_contenders = max_contenders
        self.min_contenders = min(min_contenders, max_contenders)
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
        self.name = name or "esc[" + ">".join(t.name for t in tiers) + "]"

        # cost and behaviour counters, over the policy's lifetime
        self.decisions = 0
        self.escalations = [0] * (len(tiers) - 1)
        self.overrides = [0] * (len(tiers) - 1)   # escalation changed the action
        self.tier_time = [0.0] * len(tiers)
        self.refreshes = self.added = 0
        self.refresh_time = 0.0

    def reset(self):
        """Start a new sequence: the refresh budget is per sequence."""
        self.refreshes = 0
        for pol in self.tiers:
            pol.reset()

    def stats(self):
        d = max(self.decisions, 1)
        return {"decisions": self.decisions,
                "escalation_rate": [e / d for e in self.escalations],
                "override_rate": [o / d for o in self.overrides],
                "tier_time": list(self.tier_time),
                "refresh_time": self.refresh_time, "added": self.added}

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        if self.tableau is not None and self.refreshes < self.max_refresh:
            n_live = int(live.sum())
            if n_live and n_live < max(self.min_live,
                                       self.min_frac * self.start_size):
                added, dt = _refresh_table(t, self.tableau, self.g, measured,
                                           dead_mask, live, self.budget,
                                           self.swaps, self.rng,
                                           self.logical_qubit)
                self.refresh_time += dt
                self.refreshes += 1
                self.added += added
                if added:
                    for pol in self.tiers:
                        if hasattr(pol, "_build"):
                            pol._build()
                    live = t.compatible(measured, dead_mask)
                    if not live.any():
                        return None

        acts = self.actions(measured, dead_mask, live)
        if not acts:
            return None
        self.decisions += 1
        if len(acts) == 1:
            return next(iter(acts))

        t0 = time.perf_counter()
        cand, vals = self.tiers[0].score(measured, dead_mask, live, p)
        self.tier_time[0] += time.perf_counter() - t0
        if len(cand) == 0:
            return None
        key = self.tiers[0].sense * vals
        order = np.argsort(-key, kind="stable")
        ranked, key = [cand[i] for i in order], key[order]

        for i, pol in enumerate(self.tiers[1:]):
            tol = self.margins[i] * abs(key[0])
            close = int(np.sum(key[0] - key <= tol))
            if close <= 1:
                break
            close = min(max(close, self.min_contenders), self.max_contenders,
                        len(ranked))
            self.escalations[i] += 1
            before = ranked[0]
            contenders = ranked[:close]
            t0 = time.perf_counter()
            _, v = pol.score(measured, dead_mask, live, p, cand=contenders)
            self.tier_time[i + 1] += time.perf_counter() - t0
            k = pol.sense * v
            order = np.argsort(-k, kind="stable")
            ranked, key = [contenders[j] for j in order], k[order]
            self.overrides[i] += ranked[0] != before
        return ranked[0]


class PoolQualityPolicy(_BasePolicy):
    """One-step rollout scoring each outcome by the quality of the pool it leaves.

    For an action (q, P) the two outcomes are q alive -- every operator carrying
    a different Pauli at q is gone -- and q lost, which removes every operator
    touching q. The action scores

        (1-p) * Q(pool if alive) + p * Q(pool if lost),

    with Q judged on the requirement sets of the operators that survive:

      cov    `union_coverage`: the shortest operators, each counted for what it
             adds beyond the shorter ones, so length and variety both count
      short  (1-p)^L, L the shortest remaining requirement -- length only
      disj   `union_disjoint` -- variety by strict disjointness

    When the pool runs thin it is replenished by searching the residual code
    (`residual_pool`), given `tableau`:

      - at the current state, when the live operators fall below `min_live` or
        `min_frac` of the starting table, at most `max_refresh` times per
        sequence, as `RefreshPolicy` does;
      - before scoring, for outcome branches that would leave fewer than
        `branch_min_live` operators but at least one to seed from, at most
        `max_branch_isd` per decision, lightest-seed first, `branch_budget`
        seconds each. Whatever a branch search finds satisfies the current
        constraints too, so it goes into the shared table, and every action is
        then scored on the same enlarged table.

    Searches extend the table in place, so each trial needs its own
    `table.copy()`.
    """

    sense = +1

    def __init__(self, table, quality="cov", m=16, scan=128, top_actions=None,
                 trust_output=True, tableau=None, g=3, min_live=40,
                 min_frac=0.25, max_refresh=4, branch_min_live=10,
                 branch_budget=0.02, max_branch_isd=4, budget=0.05, swaps=4,
                 rng=None, logical_qubit=0, symmetry=None):
        super().__init__(table)
        if table.n >= 63:
            raise ValueError("int64 masks; need n < 63")
        if quality not in ("cov", "short", "disj"):
            raise ValueError("quality must be 'cov', 'short' or 'disj'")
        self.quality, self.m, self.scan = quality, m, scan
        self.top_actions = top_actions
        self.trust_output = trust_output
        self.tableau, self.g = tableau, g
        self.min_live, self.min_frac, self.max_refresh = min_live, min_frac, max_refresh
        self.branch_min_live = branch_min_live
        self.branch_budget, self.max_branch_isd = branch_budget, max_branch_isd
        self.budget, self.swaps = budget, swaps
        self.rng = np.random.default_rng(rng)
        self.logical_qubit = logical_qubit
        self.symmetry = symmetry
        self.start_size = len(table)
        self.refreshes = 0
        self.searches = self.added = 0
        self.search_time = 0.0
        self.name = f"pool-{quality}" + ("+isd" if tableau is not None else "")
        self._build()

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
        self._size = len(t)

    def reset(self):
        """Start a new sequence: the refresh budget is per sequence."""
        self.refreshes = 0

    def _quality(self, r, p):
        if r.size == 0:
            return 0.0
        if self.quality == "short":
            return float((1.0 - p) ** int(popcount(r).min()))
        if self.quality == "disj":
            return union_disjoint(r, p, self.scan)
        return union_coverage(r, p, self.m, self.scan)

    def _branches(self, live, q, P):
        t = self.table
        keep = ~t.anti[:, q] & ((t.basis[:, q] == 0) | (t.basis[:, q] == P))
        return live & keep, live & ~t.supp[:, q]

    def _search(self, measured, dead, live):
        """Residual-code search seeded from the lightest live operator; returns
        how many operators it added to the table."""
        added, dt = _refresh_table(self.table, self.tableau, self.g, measured,
                                   np.asarray(dead), live, self.branch_budget,
                                   self.swaps, self.rng, self.logical_qubit)
        self.searches += 1
        self.search_time += dt
        self.added += added
        return added

    def _replenish_branches(self, measured, dead_mask, live, cand):
        """Search the thinnest outcome branches before anything is scored."""
        t = self.table
        thin = []
        for (q, P) in cand:
            la, ld = self._branches(live, q, P)
            for kind, lv in (("alive", la), ("dead", ld)):
                c = int(lv.sum())
                if 0 < c < self.branch_min_live:
                    thin.append((c, q, P, kind))
        thin.sort()
        seen, done = set(), 0
        for c, q, P, kind in thin:
            if done >= self.max_branch_isd:
                break
            key = (q, P if kind == "alive" else None)
            if key in seen:
                continue
            seen.add(key)
            la, ld = self._branches(live, q, P)
            if kind == "alive":
                m2 = dict(measured)
                m2[q] = P
                d2, lv = dead_mask, la
            else:
                m2, lv = measured, ld
                d2 = dead_mask.copy()
                d2[q] = True
            done += 1
            if self._search(m2, d2, lv):
                self._build()
                live = t.compatible(measured, dead_mask)
        return live

    def score(self, measured, dead_mask, live, p, cand=None):
        """(cand, values): the one-step pool-quality score of each action."""
        if len(self.table) != self._size:
            self._build()
        if cand is None:
            acts = self.candidate_actions(measured, dead_mask, live)
            cand = _shortlist(self.table, acts, self.top_actions)
        if self.tableau is not None and self.max_branch_isd > 0:
            live = self._replenish_branches(measured, dead_mask, live, cand)
        clear = np.int64(0)
        for q in measured:
            clear |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            clear |= np.int64(1 << int(q))
        req = self.req0 & ~clear
        dead_val = {}
        vals = []
        for (q, P) in cand:
            la, ld = self._branches(live, q, P)
            r = req & ~np.int64(1 << q)
            va = self._quality(r[la], p)
            if q not in dead_val:
                dead_val[q] = self._quality(r[ld], p)
            vals.append((1.0 - p) * va + p * dead_val[q])
        return cand, np.asarray(vals, dtype=float)

    def choose(self, measured, dead_mask, live, p):
        t = self.table
        if len(t) != self._size:
            self._build()
        if self.tableau is not None and self.refreshes < self.max_refresh:
            n_live = int(live.sum())
            if n_live and n_live < max(self.min_live,
                                       self.min_frac * self.start_size):
                self.refreshes += 1
                added, dt = _refresh_table(t, self.tableau, self.g, measured,
                                           dead_mask, live, self.budget,
                                           self.swaps, self.rng,
                                           self.logical_qubit)
                self.searches += 1
                self.search_time += dt
                self.added += added
                if added:
                    self._build()
                    live = t.compatible(measured, dead_mask)
        acts = self.candidate_actions(measured, dead_mask, live)
        if not acts:
            return None
        cand = _shortlist(t, acts, self.top_actions)
        if len(cand) == 1:
            return cand[0]
        cand, vals = self.score(measured, dead_mask, live, p, cand=cand)
        return cand[int(np.argmax(vals))]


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
