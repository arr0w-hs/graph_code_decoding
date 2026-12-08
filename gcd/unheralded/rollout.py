"""k=1 and k=2 rollouts under unheralded loss, compared across value functions.

One policy class, `RolloutValuePolicy`, in which only the value function varies,
so a comparison between value functions is not confounded by shortlists,
replenishment or tie-breaking. A value function scores the pool of operators
still usable in a branch, from their requirement sets -- the qubits each still
needs alive. All of them are probabilities in [0, 1], which is what makes the
interpolations meaningful.

Value functions
---------------
  short       (1-p)^L, L the shortest remaining requirement. Length only.
  div(tau)    "the number of logicals with distinct overlaps". From the shortest
              operators, greedily build a family in which each member overlaps
              every earlier one on at most a fraction tau of its own
              requirement set (tau=0: pairwise disjoint), and score
                  1 - prod_j (1 - (1-p)^{w_j})
              over the family, so every sufficiently different route adds
              survival probability. Variety, weighted by length.
  lin(lam)    lam * short + (1 - lam) * div(tau)
  geo(lam)    short^lam * div(tau)^(1 - lam)
  cov         `unheralded.union_coverage`: overlap-discounted length, the best
              single policy of the previous comparison, for reference.
  lp          `unheralded.union_lp`: 1 - exp(-F), F the packing LP of the
              requirement sets weighted by -log(1 - (1-p)^|R|) -- the clutter's
              fractional flow turned into a certified lower bound on the
              survival of the pool (Finner's inequality).
  lpx         `unheralded.union_lpx`: the larger of lp and the exact union
              over 12 coverage-picked sets; both are lower bounds on the
              survival of the pool, lp for spread-out routes, the exact union
              for a few overlapping ones. The best value on the small codes.
  flow        `unheralded.max_flow`: the unweighted fractional packing number
              tau* of the requirement sets. A count, not a probability, so the
              (1-p)/p mix and the stop rule compare counts.

Rollouts
--------
  k=1   score(q, P) = (1-p) V(pool if q alive) + p V(pool if q lost)
  k=2   the same one level deeper. In each branch the next measurement is
        chosen by `inner`:
          "shortest"  follow the operator with the shortest remaining
                      requirement (lowest qubit first); cheap, but it throws
                      away much of what a good value function gains.
          "best"      the action with the highest k=1 score in that branch,
                      by the policy's own value function (an expectimax of
                      depth two); `inner_top` cuts the inner candidates to
                      those whose lightest offering operator is shortest. A
                      branch with a finished operator is worth at least its
                      stop value. Inner values are cached per state.

Finished operators score (1-p)^{untested anticommutation qubits} under
trust_output=False, because those qubits stay in the requirement sets.

Replenishment
-------------
With `tableau` given, the table is topped up by searching the residual code
(`unheralded.residual_pool`): at the current state whenever the live pool runs
thin, in outcome branches that would leave too few operators, and as a rescue
when nothing is left. Searches run for a fixed number of iterations, so a run
is reproducible. They extend the table in place: each trial needs its own copy.

`backend="gap"` runs those searches in GAP (`qdistrnd_bridge`, the QDistRnd
fork's `SampleSPFPairs`) instead of `residual_pool`; same algorithm, different
random stream, so results agree in distribution but not trial for trial. The
rescue search stays in Python either way.

`GExpandPolicy` starts from a pool of g=1 operators and raises g, up to `g_max`,
when the current state's value drops below `theta` or the pool runs dry.
"""

import time

import numpy as np

from gcd.unheralded.core import (_BasePolicy, _shortlist, popcount, union_coverage,
                        union_lp, union_lpx, max_flow, residual_pool)

VALUES = ("short", "div", "lin", "geo", "cov", "lp", "lpx", "flow")


# --------------------------------------------------------------------------
# value functions on requirement bitmasks
# --------------------------------------------------------------------------
def _order(r, w, scan=None):
    """Indices of the `scan` lightest sets, lightest first; ties by bitmask,
    so the order depends on the sets and not on where they sit in the table.

    Selects in linear time before sorting, keeping every set tied at the
    cut-off weight, so the result is the same as sorting the whole table."""
    if scan is not None and r.size > scan:
        cut = np.partition(w, scan - 1)[scan - 1]
        sel = np.nonzero(w <= cut)[0]
        return sel[np.lexsort((r[sel], w[sel]))][:scan]
    idx = np.lexsort((r, w))
    return idx if scan is None else idx[:scan]


def v_short(r, p):
    if r.size == 0:
        return 0.0
    return float((1.0 - p) ** int(popcount(r).min()))


def diverse_family(r, w, tau, scan=256):
    """Greedy family, lightest first, each member overlapping every earlier
    one on at most tau * its own weight. Returns the members' weights."""
    idx = _order(r, w, scan)
    acc, ws = [], []
    for i in idx:
        ri, wi = r[i], int(w[i])
        if acc:
            ov = popcount(np.asarray(acc, dtype=np.int64) & ri)
            if (ov > tau * wi).any():
                continue
        acc.append(ri)
        ws.append(wi)
    return np.asarray(ws, dtype=np.int64)


def v_div(r, p, tau, scan=256):
    if r.size == 0:
        return 0.0
    w = popcount(r)
    if (w == 0).any():
        return 1.0
    ws = diverse_family(r, w, tau, scan)
    return float(1.0 - np.prod(1.0 - (1.0 - p) ** ws.astype(float)))


def value(r, p, kind, tau=0.5, lam=0.5, scan=256, m=16):
    if kind == "short":
        return v_short(r, p)
    if kind == "div":
        return v_div(r, p, tau, scan)
    if kind == "cov":
        return union_coverage(r, p, m, min(scan, 128))
    if kind == "lp":
        return union_lp(r, p, scan)
    if kind == "lpx":
        return union_lpx(r, p, 12, scan)
    if kind == "flow":
        return max_flow(r, scan)
    s, d = v_short(r, p), v_div(r, p, tau, scan)
    if kind == "lin":
        return lam * s + (1.0 - lam) * d
    if kind == "geo":
        return float(s ** lam * d ** (1.0 - lam))
    raise ValueError(kind)


def value_name(kind, tau=0.5, lam=0.5):
    if kind == "div":
        return f"div{tau:g}"
    if kind in ("lin", "geo"):
        return f"{kind}{lam:g}"
    return kind


# --------------------------------------------------------------------------
# the policy
# --------------------------------------------------------------------------
class RolloutValuePolicy(_BasePolicy):
    """k-step rollout with a pluggable value function; see the module doc."""

    sense = +1

    def __init__(self, table, k=1, value="short", tau=0.5, lam=0.5,
                 top_actions=None, trust_output=False, scan=256, m=16,
                 tableau=None, g=3, refresh_iters=300, branch_iters=100,
                 min_live=40, min_frac=0.25, max_refresh=6, branch_min_live=10,
                 max_branch_isd=3, max_rescue=1, swaps=4, rng=None,
                 logical_qubit=0, memo=None, backend="python", search="cc",
                 lb_p=2, lb_slack=2, lb_iter_frac=1.0, cap=None, cap_rule="light",
                 inner="shortest", inner_top=None):
        super().__init__(table)
        if table.n >= 63:
            raise ValueError("int64 masks; need n < 63")
        if k not in (1, 2):
            raise ValueError("k must be 1 or 2")
        if inner not in ("shortest", "best"):
            raise ValueError("inner must be 'shortest' or 'best'")
        self.inner, self.inner_top = inner, inner_top
        self._inner_cache = {}
        if value not in VALUES:
            raise ValueError(f"value must be one of {VALUES}")
        if backend not in ("python", "gap"):
            raise ValueError("backend must be 'python' or 'gap'")
        self.backend = backend
        if search not in ("cc", "lb"):
            raise ValueError("search must be 'cc' or 'lb'")
        if search == "lb" and backend != "python":
            raise ValueError("search='lb' needs backend='python'")
        # residual search: Canteaut-Chabaud or Lee-Brickell (iters scaled by
        # lb_iter_frac, since one LB elimination scores ~2r^2 pairs), and an
        # optional cap on the pairs a search may hand to the table
        self.search, self.lb_p, self.lb_slack = search, lb_p, lb_slack
        self.lb_iter_frac, self.cap, self.cap_rule = lb_iter_frac, cap, cap_rule
        self._p = 0.2
        self.k, self.kind, self.tau, self.lam = k, value, tau, lam
        self.top_actions, self.trust_output = top_actions, trust_output
        self.scan, self.m = scan, m
        self.tableau, self.g = tableau, g
        self.refresh_iters, self.branch_iters = refresh_iters, branch_iters
        self.min_live, self.min_frac, self.max_refresh = min_live, min_frac, max_refresh
        self.branch_min_live, self.max_branch_isd = branch_min_live, max_branch_isd
        self.max_rescue, self.swaps = max_rescue, swaps
        self.rng = np.random.default_rng(rng)
        self.logical_qubit = logical_qubit
        # a deterministic policy on a fixed table can cache its decisions; the
        # exhaustive evaluation over loss patterns revisits the same states
        self.memo = (tableau is None) if memo is None else memo
        self._cache = {}
        self.start_size = len(table)
        self.refreshes = self.rescues = 0
        self.searches = self.added = 0
        self.search_time = 0.0
        self.name = f"k{k}-{value_name(value, tau, lam)}"
        if k == 2 and inner == "best":
            self.name += "-best" + ("" if inner_top is None else str(inner_top))
        self._build()

    # -- derived masks ---------------------------------------------------
    def _build(self):
        t = self.table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        need = t.supp & ~t.anti                  # still to be measured
        req = need if self.trust_output else t.supp
        need, req = need.copy(), req.copy()
        if t.target is not None:
            need[:, t.target] = False
            req[:, t.target] = False
        self.need0 = (need.astype(np.int64) * bit).sum(axis=1)
        self.req0 = (req.astype(np.int64) * bit).sum(axis=1)
        self._size = len(t)

    def reset(self):
        self.refreshes = self.rescues = 0

    def _sync(self):
        if len(self.table) != self._size:
            self._build()
            self._cache.clear()
            self._inner_cache.clear()

    # -- pieces ----------------------------------------------------------
    def _value(self, r, p):
        return value(r, p, self.kind, self.tau, self.lam, self.scan, self.m)

    def _branches(self, live, q, P):
        t = self.table
        keep = ~t.anti[:, q] & ((t.basis[:, q] == 0) | (t.basis[:, q] == P))
        return live & keep, live & ~t.supp[:, q]

    def _inner_action(self, live, clear):
        """The measurement taken inside a k=2 rollout: the lowest qubit of the
        live operator with the shortest remaining requirement, in its basis."""
        if not live.any():
            return None
        req = np.where(live, popcount(self.req0 & ~clear), np.iinfo(np.int64).max)
        i = int(np.argmin(req))
        nd = int(self.need0[i] & ~clear)
        if nd == 0:
            return None                          # that operator is finished
        q = (nd & -nd).bit_length() - 1
        return q, int(self.table.basis[i, q])

    def _inner_actions(self, live, clear):
        """Distinct (qubit, basis) offered by the live operators' unmeasured
        requirements, cut to `inner_top` by their lightest offering operator."""
        t = self.table
        rem = self.need0 & ~clear
        rem_live = np.where(live, rem, 0)
        union = int(np.bitwise_or.reduce(rem_live)) if rem_live.size else 0
        acts, w = [], []
        wl = popcount(self.req0 & ~clear)
        while union:
            low = union & -union
            q = low.bit_length() - 1
            union ^= low
            sel = live & (((rem >> np.int64(q)) & 1) != 0)
            for P in np.unique(t.basis[sel, q]):
                acts.append((q, int(P)))
                w.append(int(wl[sel & (t.basis[:, q] == P)].min()))
        if self.inner_top is not None and len(acts) > self.inner_top:
            order = sorted(range(len(acts)), key=lambda i: (w[i], acts[i]))
            acts = [acts[i] for i in order[:self.inner_top]]
        return acts

    def _best_inner(self, live, clear, p):
        key = (int(clear), live.tobytes(), p)
        hit = self._inner_cache.get(key)
        if hit is not None:
            return hit
        r = (self.req0 & ~clear)[live]
        done = live & ((self.need0 & ~clear) == 0)
        best = self._value((self.req0 & ~clear)[done], p) if done.any() else None
        acts = self._inner_actions(live, clear) if (best is None or best < 1.0) else []
        if not acts and best is None:
            best = self._value(r, p)
        dead_val = {}
        for (q, P) in acts:
            la, ld = self._branches(live, q, P)
            c2 = clear | np.int64(1 << q)
            if q not in dead_val:
                dead_val[q] = self._value((self.req0 & ~c2)[ld], p)
            v = (1.0 - p) * self._value((self.req0 & ~c2)[la], p) + p * dead_val[q]
            if best is None or v > best:
                best = v
        self._inner_cache[key] = best
        return best

    def _branch_value(self, live, clear, p, depth):
        r = (self.req0 & ~clear)[live]
        if depth <= 1 or r.size == 0:
            return self._value(r, p)
        if self.inner == "best":
            return self._best_inner(live, clear, p)
        a = self._inner_action(live, clear)
        if a is None:
            return self._value(r, p)
        q, P = a
        la, ld = self._branches(live, q, P)
        c2 = clear | np.int64(1 << q)
        return ((1.0 - p) * self._value((self.req0 & ~c2)[la], p)
                + p * self._value((self.req0 & ~c2)[ld], p))

    @staticmethod
    def _clear(measured, dead_mask):
        c = np.int64(0)
        for q in measured:
            c |= np.int64(1 << q)
        for q in np.nonzero(dead_mask)[0]:
            c |= np.int64(1 << int(q))
        return c

    # -- replenishment ---------------------------------------------------
    def _search(self, measured, dead_mask, live, iters, g):
        """Search the residual code and add what is found to the table."""
        xs, zs = self._find(measured, dead_mask, live, iters, g)
        added = self.table.extend(xs, zs)
        self.added += added
        if added:
            self._sync()
        return added

    def _find(self, measured, dead_mask, live, iters, g):
        """Search the residual code, seeded from the lightest live operator.
        Returns (xs, zs) without touching the table."""
        t = self.table
        k = int(np.argmax(np.where(live, -t.weights, -np.inf)))
        t0 = time.perf_counter()
        dead = np.nonzero(dead_mask)[0].tolist()
        if self.backend == "gap":
            from gcd.sampling.qdistrnd_bridge import gap_residual_pool
            xs, zs = gap_residual_pool(self.tableau, g, t.xs[k], t.zs[k], measured,
                                       dead, t.n, target_qubit=t.target, num=iters,
                                       seed=int(self.rng.integers(2 ** 31)),
                                       logical_qubit=self.logical_qubit)
        else:
            if self.search == "lb":
                iters = max(1, int(round(iters * self.lb_iter_frac)))
            xs, zs = residual_pool(self.tableau, g, t.xs[k], t.zs[k], measured,
                                   dead, t.n, target_qubit=t.target, swaps=self.swaps,
                                   rng=self.rng, logical_qubit=self.logical_qubit,
                                   iters=iters, method=self.search, lb_p=self.lb_p,
                                   lb_slack=self.lb_slack, cap=self.cap,
                                   cap_rule=self.cap_rule, cap_p=self._p)
        self.search_time += time.perf_counter() - t0
        self.searches += 1
        return xs, zs

    def _req_of(self, xs, zs, clear):
        """Requirement bitmasks of operators not (yet) in the table, under this
        policy's convention, with the qubits in `clear` already settled."""
        from gcd.unheralded.core import OperatorTable
        if len(xs) == 0:
            return np.zeros(0, dtype=np.int64)
        t = self.table
        o = OperatorTable(xs, zs, t.n, t.g, t.target)
        bit = (1 << np.arange(t.n, dtype=np.int64))
        req = (o.supp & ~o.anti) if self.trust_output else o.supp.copy()
        req = req.copy()
        if t.target is not None:
            req[:, t.target] = False
        return (req.astype(np.int64) * bit).sum(axis=1) & ~clear

    def _search_g(self):
        return self.g

    def _replenish_branches(self, measured, dead_mask, live, cand):
        thin = []
        for (q, P) in cand:
            la, ld = self._branches(live, q, P)
            for kind, lv in (("alive", la), ("dead", ld)):
                c = int(lv.sum())
                if 0 < c < self.branch_min_live:
                    thin.append((c, q, P, kind))
        thin.sort()
        done, seen = 0, set()
        for c, q, P, kind in thin:
            if done >= self.max_branch_isd:
                break
            key = (q, P if kind == "alive" else None)
            if key in seen:
                continue
            seen.add(key)
            la, ld = self._branches(live, q, P)
            if kind == "alive":
                m2, d2, lv = dict(measured), dead_mask, la
                m2[q] = P
            else:
                m2, lv = measured, ld
                d2 = dead_mask.copy()
                d2[q] = True
            done += 1
            if self._search(m2, d2, lv, self.branch_iters, self._search_g()):
                live = self.table.compatible(measured, dead_mask)
        return live

    def rescue(self, measured, dead_mask):
        """Called by `run_trial` when no operator is left: one fresh search on
        the residual code, seeded by a solve, may still find one."""
        if self.tableau is None or self.rescues >= self.max_rescue:
            return False
        from gcd.sampling.canteaut_chabaud import cc_shortest_logical
        from gcd.unheralded.measurement_sequence import single_qubit_measurement
        t = self.table
        self.rescues += 1
        meas = [single_qubit_measurement((P & 1, P >> 1), q, t.n)
                for q, P in measured.items()]
        t0 = time.perf_counter()
        try:
            r = cc_shortest_logical(self.tableau, np.nonzero(dead_mask)[0].tolist(),
                                    self._search_g(), target_qubit=t.target,
                                    measurements=meas, iters=self.refresh_iters,
                                    swaps=self.swaps, rng=self.rng,
                                    logical_qubit=self.logical_qubit)
        except Exception:
            r = {"success": False}
        self.search_time += time.perf_counter() - t0
        self.searches += 1
        if not r.get("success"):
            return False
        added = t.extend(r["x"][None, :], r["z"][None, :])
        self.added += added
        if added:
            self._sync()
            live = t.compatible(measured, dead_mask)
            if live.any():
                self._search(measured, dead_mask, live, self.refresh_iters,
                             self._search_g())
        return bool(added)

    def _maybe_refresh(self, measured, dead_mask, live, p):
        n_live = int(live.sum())
        if (n_live and self.refreshes < self.max_refresh
                and n_live < max(self.min_live, self.min_frac * self.start_size)):
            self.refreshes += 1
            if self._search(measured, dead_mask, live, self.refresh_iters,
                            self._search_g()):
                live = self.table.compatible(measured, dead_mask)
        return live

    # -- scoring ---------------------------------------------------------
    def score(self, measured, dead_mask, live, p, cand=None):
        self._sync()
        self._p = p                              # loss rate for the search cap
        if cand is None:
            cand = _shortlist(self.table, self.candidate_actions(measured, dead_mask, live),
                              self.top_actions)
        if self.tableau is not None and self.max_branch_isd > 0:
            live = self._replenish_branches(measured, dead_mask, live, cand)
        clear = self._clear(measured, dead_mask)
        vals, dead_val = [], {}
        for (q, P) in cand:
            la, ld = self._branches(live, q, P)
            c1 = clear | np.int64(1 << q)
            va = self._branch_value(la, c1, p, self.k)
            if q not in dead_val:
                dead_val[q] = self._branch_value(ld, c1, p, self.k)
            vals.append((1.0 - p) * va + p * dead_val[q])
        return cand, np.asarray(vals, dtype=float)

    def stop(self, measured, dead_mask, live, p):
        """Something is finishable: stop, or measure on for a better operator?

        Only asked under trust_output=False, where a finished operator still
        needs its untested anticommutation qubits alive. Stops when the value of
        the finished operators, by this policy's own value function, is at least
        the best action's score. The action found is kept for `choose`.
        """
        self._sync()
        state = (tuple(sorted(measured.items())), dead_mask.tobytes())
        if self.memo and ("stop", state, p) in self._cache:
            go_on = self._cache[("stop", state, p)]
        else:
            clear = self._clear(measured, dead_mask)
            done = live & ((self.need0 & ~clear) == 0)
            stop_val = self._value((self.req0 & ~clear)[done], p)
            acts = self.candidate_actions(measured, dead_mask, live)
            go_on = None
            if acts and stop_val < 1.0:
                cand = _shortlist(self.table, acts, self.top_actions)
                cand, vals = self.score(measured, dead_mask, live, p, cand=cand)
                i = int(np.argmax(vals))
                if vals[i] > stop_val + 1e-12:
                    go_on = cand[i]
            if self.memo:
                self._cache[("stop", state, p)] = go_on
        if go_on is None:
            return True
        self._pending = (state, go_on)
        return False

    def choose(self, measured, dead_mask, live, p):
        self._sync()
        pend = getattr(self, "_pending", None)
        if pend is not None:
            self._pending = None
            if pend[0] == (tuple(sorted(measured.items())), dead_mask.tobytes()):
                return pend[1]
        key = None
        if self.memo:
            key = (tuple(sorted(measured.items())), dead_mask.tobytes(), p)
            hit = self._cache.get(key)
            if hit is not None:
                return hit
        if self.tableau is not None:
            live = self._maybe_refresh(measured, dead_mask, live, p)
        acts = self.candidate_actions(measured, dead_mask, live)
        if not acts:
            return None
        cand = _shortlist(self.table, acts, self.top_actions)
        if len(cand) == 1:
            a = cand[0]
        else:
            cand, vals = self.score(measured, dead_mask, live, p, cand=cand)
            a = cand[int(np.argmax(vals))]
        if key is not None:
            self._cache[key] = a
        return a


class GExpandPolicy(RolloutValuePolicy):
    """Start from g=1 operators and raise g only when it seems necessary.

    Operators with smaller anticommutation sets leave fewer qubits untested,
    which is what trust_output=False charges for, and put the encoded qubit on
    fewer physical qubits; the price is a thinner pool. g goes up by one, to at
    most `g_max`, by one of two rules -- and always when the pool has run dry
    (via `rescue`):

      threshold  when the value of the current state falls below `theta`.
                 Crude: at p >= 0.2 it fired at the first decision in most
                 trials, so g=3 was reached almost at once.
      probe      a paired test. Two short searches on the current state, with
                 `probe_iters` information sets each, one at the current g and
                 one at g+1; the live pool plus each probe's operators is
                 scored with the policy's own value function, and g is raised
                 only if the g+1 pool is better by more than `margin`. Probing
                 at the current g as well keeps the comparison fair -- any
                 extra search finds more operators -- and its operators are
                 kept either way, as replenishment; those found at g+1 are kept
                 only if g is raised. A check is due at the first decision,
                 when the state's value has fallen by more than `drop` (a
                 fraction) since the last check, or when the live pool is below
                 `min_live`; at most `max_probes` per sequence.
    """

    def __init__(self, table, g_start=1, g_max=3, theta=0.5, raise_rule="threshold",
                 probe_iters=60, margin=0.01, drop=0.10, max_probes=6, **kw):
        super().__init__(table, **kw)
        if raise_rule not in ("threshold", "probe"):
            raise ValueError("raise_rule must be 'threshold' or 'probe'")
        self.g_start, self.g_max, self.theta = g_start, g_max, theta
        self.raise_rule = raise_rule
        self.probe_iters, self.margin = probe_iters, margin
        self.drop, self.max_probes = drop, max_probes
        self.g_cur = g_start
        self.raises = []                         # (step, new g) per sequence
        self.probes = 0
        self._last_checked = None
        self._step = 0
        self.name = f"gexp{'P' if raise_rule == 'probe' else ''}-{self.name}"

    def reset(self):
        super().reset()
        self.g_cur = self.g_start
        self.raises = []
        self.probes = 0
        self._last_checked = None
        self._step = 0

    def _probe(self, measured, dead_mask, live, p):
        """The paired test; returns the (possibly updated) live mask."""
        self.probes += 1
        clear = self._clear(measured, dead_mask)
        r_live = (self.req0 & ~clear)[live]
        same = self._find(measured, dead_mask, live, self.probe_iters, self.g_cur)
        up = self._find(measured, dead_mask, live, self.probe_iters, self.g_cur + 1)
        v_same = self._value(np.concatenate([r_live, self._req_of(*same, clear)]), p)
        v_up = self._value(np.concatenate([r_live, self._req_of(*up, clear)]), p)
        t = self.table
        added = t.extend(*same)
        if v_up > v_same + self.margin:
            self.g_cur += 1
            self.raises.append((self._step, self.g_cur))
            added += t.extend(*up)
            v_same = v_up
        self.added += added
        if added:
            self._sync()
            live = t.compatible(measured, dead_mask)
        self._last_checked = v_same
        return live

    def _search_g(self):
        return self.g_cur

    def _raise(self, measured, dead_mask, live):
        if self.g_cur >= self.g_max:
            return live
        self.g_cur += 1
        self.raises.append((self._step, self.g_cur))
        if live.any() and self._search(measured, dead_mask, live,
                                       self.refresh_iters, self.g_cur):
            live = self.table.compatible(measured, dead_mask)
        return live

    def rescue(self, measured, dead_mask):
        while True:
            if super().rescue(measured, dead_mask):
                return True
            if self.g_cur >= self.g_max:
                return False
            self.g_cur += 1
            self.raises.append((self._step, self.g_cur))
            self.rescues = 0                     # a fresh attempt at the new g

    def choose(self, measured, dead_mask, live, p):
        self._sync()
        self._step += 1
        if live.size != len(self.table):        # the table grew since `live`
            live = self.table.compatible(measured, dead_mask)
        if live.any() and self.g_cur < self.g_max:
            v = self._value((self.req0 & ~self._clear(measured, dead_mask))[live], p)
            if self.raise_rule == "threshold":
                if v < self.theta:
                    live = self._raise(measured, dead_mask, live)
            elif self.probes < self.max_probes and (
                    self._last_checked is None
                    or v < (1.0 - self.drop) * self._last_checked
                    or int(live.sum()) < self.min_live):
                live = self._probe(measured, dead_mask, live, p)
        return super().choose(measured, dead_mask, live, p)


# --------------------------------------------------------------------------
# value from separate X and Z pools
# --------------------------------------------------------------------------
def sample_logical(tableau, which, target=None, iters=500, slack=2, lb_p=2,
                   logical_qubit=0, rng=None):
    """Distinct low-weight representatives of the logical X ("x") or Z ("z").

    Lee-Brickell: a random information set, one elimination, the logical
    reduced against it plus every sum of up to `lb_p` reduced stabiliser rows.
    Everything within `slack` of the lightest representative seen is kept
    (the cut tightens as lighter ones turn up), so the pool has variety and not
    just the minimum. The target qubit goes last in the order, so it is never
    a pivot; with `target` given, only representatives acting on it are kept,
    since only those can sit in a pair that anticommutes there. Returns the
    per-qubit Paulis, (N, n) uint8 with 0=I, 1=X, 2=Z, 3=Y, lightest first.
    """
    import tableau as ta
    import stabiliser_code as sc
    from gcd.sampling.isd import rref_gf2, _row_sums
    rng = np.random.default_rng(rng)
    T2, xlog, zlog = sc.initialise_logical_basis(ta.to_gf2_tableau(tableau),
                                                 logical_qubit=logical_qubit)
    T2 = np.ascontiguousarray(T2, dtype=np.uint8)
    v0 = np.asarray(ta.to_gf2_tableau(xlog if which == "x" else zlog)).ravel()
    v0 = v0.astype(np.uint8)
    n = T2.shape[1] // 2
    seen, best = {}, n
    for _ in range(iters):
        perm = rng.permutation(n)
        if target is not None:
            perm = np.concatenate([perm[perm != target], [target]])
        order = np.empty(2 * n, dtype=int)
        order[0::2], order[1::2] = perm, perm + n
        Ep, piv = rref_gf2(T2[:, order])
        E = np.zeros_like(Ep)
        E[:, order] = Ep
        v = v0.copy()
        for i, c in enumerate(order[piv]):
            if v[c]:
                v ^= E[i]
        V = np.concatenate([_row_sums(v, E, k) for k in range(lb_p + 1)])
        P = (V[:, :n] + 2 * V[:, n:]).astype(np.uint8)
        if target is not None:
            P = P[P[:, target] != 0]
        w = (P != 0).sum(axis=1)
        if w.size:
            best = min(best, int(w.min()))
        for row in P[w <= best + slack]:
            seen.setdefault(row.tobytes(), row)
    S = np.array([r for r in seen.values() if (r != 0).sum() <= best + slack])
    if S.size == 0:
        return np.zeros((0, n), dtype=np.uint8)
    return S[np.argsort((S != 0).sum(axis=1), kind="stable")]


class XZPoolPolicy(RolloutValuePolicy):
    """k=1 rollout valued on separate pools of X and Z representatives.

    The pair table still supplies the actions and decides when an operator is
    finished; only the value changes. Each pool is followed as a minor of its
    clutter: a loss deletes the representatives through that qubit, measuring
    P on q deletes those carrying neither I nor P there and contracts q in the
    rest. A branch is worth

        combine(V(surviving X requirements), V(surviving Z requirements)),

    V being `pool_value` ("lp": `union_lp`, the survival-weighted max flow;
    "lpx": `union_lpx`, the larger of that and the exact union of 12 sets;
    "flow": `max_flow`, the unweighted fractional packing number),
    and combine "prod" or "min". The product is the probability that some x and
    some z both survive if the two pools were independent (Harris: it is a
    lower bound on that joint event, for the true unions); it ignores that a
    pair must also anticommute on at most g qubits. The stop rule compares the
    finished *pairs*, valued by V, with the best action.
    """

    def __init__(self, table, tableau, pool_value="lp", combine="prod",
                 iters=500, slack=2, rng=0, **kw):
        kw.setdefault("trust_output", False)
        super().__init__(table, k=1, value="cov", **kw)
        if pool_value not in ("lp", "lpx", "flow") or combine not in ("prod", "min"):
            raise ValueError("pool_value in (lp, lpx, flow), combine in (prod, min)")
        self.pool_value, self.combine = pool_value, combine
        n, t = table.n, table.target
        bit = 1 << np.arange(n, dtype=np.int64)
        self.pools = []
        for which in ("x", "z"):
            P = sample_logical(tableau, which, t, iters, slack, rng=rng)
            s = P != 0
            if t is not None:
                s[:, t] = False
            self.pools.append((P, (s.astype(np.int64) * bit).sum(axis=1)))
        self.name = f"k1-xz-{pool_value}-{combine}"

    def _value(self, r, p):
        if self.pool_value == "lp":
            return union_lp(r, p, self.scan)
        if self.pool_value == "flow":
            return max_flow(r, self.scan, self.table.n)
        return union_lpx(r, p, 12, self.scan)

    def _pool_live(self, measured, dead_mask):
        out = []
        for P, _ in self.pools:
            ok = ~(P[:, dead_mask] != 0).any(axis=1)
            for q, B in measured.items():
                ok &= (P[:, q] == 0) | (P[:, q] == B)
            out.append(ok)
        return out

    def _xz_value(self, lives, clear, p):
        v = [self._value((req & ~clear)[l], p)
             for (_, req), l in zip(self.pools, lives)]
        return v[0] * v[1] if self.combine == "prod" else min(v)

    def score(self, measured, dead_mask, live, p, cand=None):
        self._sync()
        if cand is None:
            cand = _shortlist(self.table, self.candidate_actions(measured, dead_mask, live),
                              self.top_actions)
        lives = self._pool_live(measured, dead_mask)
        clear = self._clear(measured, dead_mask)
        vals, dead_val = [], {}
        for (q, P) in cand:
            c1 = clear | np.int64(1 << q)
            alive = [l & ((B[:, q] == 0) | (B[:, q] == P))
                     for (B, _), l in zip(self.pools, lives)]
            va = self._xz_value(alive, c1, p)
            if q not in dead_val:
                dead = [l & (B[:, q] == 0) for (B, _), l in zip(self.pools, lives)]
                dead_val[q] = self._xz_value(dead, c1, p)
            vals.append((1.0 - p) * va + p * dead_val[q])
        return cand, np.asarray(vals, dtype=float)


class Replenished(_BasePolicy):
    """Gives a baseline policy the same current-state replenishment and rescue
    as the rollouts, so a comparison on a large graph is not decided by who
    gets to search the residual code."""

    def __init__(self, inner, tableau, g=3, **kw):
        super().__init__(inner.table)
        self.inner = inner
        self.helper = RolloutValuePolicy(inner.table, tableau=tableau, g=g,
                                         max_branch_isd=0, **kw)
        self.name = inner.name

    def reset(self):
        self.helper.reset()
        self.inner.reset()

    @property
    def added(self):
        return self.helper.added

    def rescue(self, measured, dead_mask):
        return self.helper.rescue(measured, dead_mask)

    def choose(self, measured, dead_mask, live, p):
        self.helper._sync()
        live = self.helper._maybe_refresh(measured, dead_mask, live, p)
        if hasattr(self.inner, "_build") and getattr(self.inner, "_size", None) != len(self.table):
            self.inner._build()
        return self.inner.choose(measured, dead_mask, live, p)
