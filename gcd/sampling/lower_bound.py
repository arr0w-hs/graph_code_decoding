"""Certified lower bounds on the minimum g-SPF support.

`isd` and the BP-OSD heuristic both return upper bounds, and the CP-SAT
minimisation only certifies optimality when it runs to completion -- at n=72 it
usually does not. This module supplies the missing side of the bracket: a
*proof* that no g-SPF pair can be shorter than some value, obtained without
solving the minimisation. Pairing it with an ISD run turns a one-sided guess
into a bracket, and on most instances closes it.

Two independent families are implemented, and `gspf_lower_bound` returns the
best of them. They fail in different places, so neither replaces the other.

  relaxation   `coset_relaxation_bound` drops the coupling between x and z and
               solves three independent minimum-weight coset problems. Cheap
               (sub-second up to n=49, a few seconds at n=72) and usually much
               the stronger -- on the benchmark instances it proves the ISD
               answer optimal outright. It cannot see the g-condition at all,
               since that condition is what couples the two operators.
  certificate  the block method below, which does see the g-condition: it works
               by asking the feasibility solver real questions about the actual
               constrained problem. Weaker in practice, and slower, but it is
               not a relaxation and so it can certify things the relaxation
               structurally cannot.

The relaxation runs first; if it already reaches the incumbent, the block
search is skipped.

The certificate
---------------
In this formulation "qubit q is lost" and "the solution may not touch qubit q"
are the same constraint -- `gspf_ilp` pins the support of x and z on the lost
set to zero. So for a block of qubits B:

    if the g-SPF problem with loss set L u B is INFEASIBLE,
    then every solution of the problem with loss set L has support meeting B.

For pairwise *disjoint* blocks B_1..B_k each certified this way, every solution
hits each one, and disjointness means those hits are distinct qubits:

    opt(L) >= k.

A block can be worth more than one. Writing c(B) for the least |supp n B| over
all solutions, sum_j c(B_j) is still valid, and c(B) >= w+1 is certified by
showing that L u (B \\ S) is infeasible for every S c B with |S| = w: a solution
with |supp n B| <= w would avoid B \\ S for one such S.

Finding the blocks
------------------
A block is useful only when it is a *cut* -- something every solution has to
cross -- and cuts are not found by guessing subsets. They are found by letting
the solver point at them. Each test that comes back feasible returns a witness
solution avoiding the current block, and any qubit added to the block must be
one the witness touches, or the same witness defeats the next test too. So the
block grows along a chain of counterexamples, one qubit per round, each round
killing at least the witness that motivated it, until no solution can get past
it. Ties are broken towards the qubit seen in the most witnesses so far, the
usual greedy hitting-set rule.

Why a viable solution helps
---------------------------
It does nothing for relaxation-style bounds, but here it is what makes the
search cheap. Every block must meet the incumbent's support -- the incumbent
avoids anything else -- so the seeds are drawn from there, ~19 qubits at n=72
rather than the ~50 survivors. Note that only the *seed* is confined that way:
growth reaches wherever the witnesses lead, and a cut generally has to. The
incumbent also supplies the stopping rule, since the bound can never exceed its
support U, so reaching k = U proves it optimal without running the minimisation.

Cost
----
  free      `update_T_and_logi_after_loss` returns ok=False when no logical can
            be cleaned off the enlarged loss set. Pure GF(2) rank work, no
            solver, microseconds per block. Ignores the g-condition, so it is
            weaker than the full test but costs nothing; it is swept over the
            singletons first in case it settles some outright.
  solver    the existence check (`minimise_support=False`), ~0.14 s at n=72 on
            top of the reduction. Only a status of INFEASIBLE certifies --
            a censored solve returns UNKNOWN and is treated as undecided, so a
            small `solver_time` costs quality and never correctness.

Calibration
-----------
The bound sees the actual loss pattern, so it beats the closed form in
`distance_bound`, but expect it to saturate near the code distance rather than
at the true optimum: disjoint cuts are each crossed once by a logical string,
and a g-SPF pair is two strings. The reliable win is optimality *proofs* on
small instances and a genuine bracket [bound, U] instead of a one-sided guess on
large ones.
"""

import math
import time
from collections import Counter
from itertools import combinations

import numpy as np
from ortools.sat.python import cp_model

import tableau as ta
import stabiliser_code as sc
from generalised_spf import (gspf_ilp, update_T_and_logi_after_loss,
                             update_measurements_after_losses)

# verdicts returned by the block test
AVOIDABLE = "avoidable"      # a solution missing the block exists -> worthless
CERTIFIED = "certified"      # proven impossible to miss -> worth +1
UNDECIDED = "undecided"      # solver censored or budget spent -> treated as worthless


def support_qubits(x, z, n):
    """Qubits on which the pair (x, z) acts at all."""
    x = np.asarray(ta.to_gf2_tableau(np.asarray(x).ravel())).ravel().astype(np.uint8)
    z = np.asarray(ta.to_gf2_tableau(np.asarray(z).ravel())).ravel().astype(np.uint8)
    return np.flatnonzero(x[:n] | x[n:] | z[:n] | z[n:])


def distance_bound(d, g):
    """Free closed form: opt >= ceil((3d - g) / 2), d the code distance.

    x, z and their product x+z are all nontrivial logicals, so each has weight
    at least d. On a qubit where x and z both act they either agree (and cancel
    in x+z) or disagree (and land in the anticommutation set, of size <= g), so
    |supp(x+z)| = |union| - |intersection| + |anti|. Eliminating the
    intersection between that and |union| = |x| + |z| - |intersection| gives
    2|union| >= 3d - g.

    Valid for any loss pattern, since a solution of the reduced problem lifts to
    a nontrivial logical of the original code. Combine with the block bound by
    taking the maximum -- they bound the same quantity, so they do not add.
    """
    return max(1, -(-(3 * int(d) - int(g)) // 2))



# --------------------------------------------------------------------------
# Relaxation: decouple the pair into three independent coset problems
# --------------------------------------------------------------------------
def _logical_basis(tableau, logical_qubit=0):
    """(T, xlogical, zlogical) for one logical qubit, as uint8.

    Split out because deriving it runs a full logical-operator basis search --
    0.36 s at n=72, more than some of the solves that follow -- and both the
    relaxation and the block certificate need the same one. Compute it once and
    hand it to both.
    """
    T = ta.to_gf2_tableau(tableau)
    T2, xlog, zlog = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
    return (T2,
            np.asarray(ta.to_gf2_tableau(xlog)).ravel().astype(np.uint8),
            np.asarray(ta.to_gf2_tableau(zlog)).ravel().astype(np.uint8))


def _coset_min_bound(T_red, v_red, measurements_red, target_reduced=None,
                     max_time=5.0):
    """Certified lower bound on the least qubit-wise weight in v_red + rowspace(T_red).

    A plain minimum-weight coset problem: no anticommutation set, so none of the
    quadratic AND-auxiliaries the joint model needs, half the binaries, and no
    coupling. Returns (bound, objective, status_name); `bound` is CP-SAT's dual
    bound, which is valid whether or not the solve ran to completion -- so a
    small `max_time` costs tightness and never soundness.

    The GF(2) arithmetic goes in as native `AddBoolXOr` parity constraints
    rather than the integer-slack form (`raw - 2k in [0,1]`) that `gspf_ilp`
    uses. CP-SAT propagates parity directly and the model stays purely Boolean,
    which measures about twice as fast across these codes for identical bounds.
    Note that both encodings collapse single-threaded -- the Y coset of BB(6,6)
    times out at one worker either way -- so `num_search_workers` is left at the
    solver's own default rather than pinned.
    """
    num_stab, m = T_red.shape
    n = m // 2
    v = np.asarray(v_red).ravel().astype(int)

    model = cp_model.CpModel()
    b = [model.NewBoolVar(f"b_{i}") for i in range(num_stab)]
    one = model.NewBoolVar("one")
    model.Add(one == 1)          # pads a parity constraint from odd to even

    val = []
    for j in range(m):
        # v[j] = v_red[j] + sum_i b_i T[i,j]  (mod 2)
        lits = [model.NewBoolVar(f"v_{j}")]
        lits += [b[i] for i in range(num_stab) if T_red[i, j]]
        model.AddBoolXOr(lits if int(v[j]) == 1 else lits + [one])
        val.append(lits[0])

    v_x, v_z = val[:n], val[n:]

    support = []
    for q in range(n):
        sq = model.NewBoolVar(f"supp_{q}")
        model.AddMaxEquality(sq, [v_x[q], v_z[q]])
        support.append(sq)

    # the pair anticommutes on the target, so all three operators act there
    if target_reduced is not None:
        model.Add(support[target_reduced] == 1)

    for meas in measurements_red:
        meas = np.asarray(meas).ravel().astype(int)
        lits = ([v_x[q] for q in range(n) if meas[n + q]]
                + [v_z[q] for q in range(n) if meas[q]])
        model.AddBoolXOr(lits + [one])         # commute: parity must be even

    model.Minimize(sum(support))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_time
    status = solver.Solve(model)
    name = solver.StatusName(status)

    if status == cp_model.INFEASIBLE:
        return None, None, name
    bound = int(math.ceil(solver.BestObjectiveBound() - 1e-9))
    obj = (int(round(solver.ObjectiveValue()))
           if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None)
    return max(0, bound), obj, name


def coset_relaxation_bound(tableau, lost_qubits, g, target_qubit=None,
                           measurements=(), coset_time=5.0, upper=None,
                           basis=None, logical_qubit=0):
    """Lower bound from dropping the coupling between x and z.

    Relax the pair into three independent minimum-weight coset problems: x over
    the X-logical coset, z over the Z-logical coset, and x + z over the coset of
    their product, which is itself a nontrivial logical. Write their minima
    d_X, d_Z, d_Y and let U be the joint support.

    Two bounds come out, and neither dominates the other.

    Directly: each of x, z and x + z is supported inside the union, since a
    product can only act where a factor acts. So

        U >= max(d_X, d_Z, d_Y),

    and d_Y is usually the binding one -- the product has to reach across both
    operators, which is exactly what the joint support measures.

    By counting: with I the intersection of the two supports and a = |anti| <= g,
    a qubit where both act either agrees (and cancels in x + z) or disagrees,
    which is precisely what puts it in the anticommutation set. So
    |supp(x+z)| = (U - I) + a, and substituting I = |supp x| + |supp z| - U,

        2U >= |supp x| + |supp z| + |supp(x+z)| - a >= d_X + d_Z + d_Y - g.

    When g is even the parity condition gives a <= g - 1, worth one more unit.
    This one wins when the three minima are unbalanced enough that
    d_X + d_Z - g exceeds d_Y.

    Each coset minimum is loss-aware (the lost qubits are gone from the reduced
    code), respects the measurements, and inherits the target constraint -- the
    pair anticommutes there, so all three operators act there -- which makes
    this strictly sharper than the closed form in `distance_bound`.

    The three sub-models carry none of the joint model's quadratic
    anticommutation auxiliaries and half its binaries, so they solve in well
    under a second where the joint minimisation needs tens.

    `upper` is the incumbent's support, if known. The product coset is solved
    first because it is nearly always the binding one, and if its minimum
    already reaches `upper` the other two are never built.

    Returns a dict with `bound`, the pieces actually solved, and their
    statuses.
    """
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    T2, xlog, zlog = basis if basis is not None else _logical_basis(
        T, logical_qubit=logical_qubit)
    lost = sorted(int(q) for q in lost_qubits)

    T_red, x_red, z_red, indices, ok = update_T_and_logi_after_loss(
        T2, [xlog.copy(), zlog.copy()], lost)
    if not ok:
        return {"bound": None, "status": "no clean logical", "pieces": {}}

    T_red = np.asarray(T_red, dtype=np.uint8)
    x_red = np.asarray(x_red).ravel().astype(np.uint8)
    z_red = np.asarray(z_red).ravel().astype(np.uint8)
    y_red = x_red ^ z_red                      # the product logical's coset

    indices = np.asarray(indices)
    target_reduced = None
    if target_qubit is not None:
        if target_qubit not in indices:
            return {"bound": None, "status": "target lost", "pieces": {}}
        target_reduced = int(np.where(indices == target_qubit)[0][0])

    meas_red = update_measurements_after_losses(
        [list(np.asarray(mm).ravel()) for mm in measurements], lost, 2 * n)

    pieces, statuses = {}, {}
    # the product coset first: it binds in nearly every case, so when it alone
    # settles the question the other two are never built
    for tag, v in (("y", y_red), ("x", x_red), ("z", z_red)):
        bnd, obj, name = _coset_min_bound(T_red, v, meas_red,
                                          target_reduced=target_reduced,
                                          max_time=coset_time)
        if bnd is None:                        # a coset with no representative
            return {"bound": None, "status": f"{tag}-coset infeasible",
                    "pieces": pieces}
        pieces[tag] = {"bound": bnd, "optimum": obj, "status": name}
        statuses[tag] = name
        if upper is not None and bnd >= upper:
            # supp(x), supp(z) and supp(x+z) all sit inside the joint support,
            # so this one coset already proves the incumbent optimal
            return {"bound": int(bnd), "status": "ok", "pieces": pieces,
                    "direct": int(bnd), "averaged": None,
                    "short_circuit": tag,
                    "exact": all(t == "OPTIMAL" for t in statuses.values())}

    g_eff = g if g % 2 == 1 else g - 1         # the anticommutation set is odd
    total = sum(p["bound"] for p in pieces.values())
    averaged = -(-(total - g_eff) // 2)
    direct = max(p["bound"] for p in pieces.values())
    bound = max(1, direct, averaged)
    return {"bound": int(bound), "status": "ok", "pieces": pieces,
            "direct": int(direct), "averaged": int(max(1, averaged)),
            "short_circuit": None,
            "exact": all(t == "OPTIMAL" for t in statuses.values())}


class _BlockTester:
    """Answers 'can a g-SPF solution avoid this block?', with caching.

    The logical basis is derived once in the constructor rather than per call;
    `generalised_spf_logical` would redo that work on every test, and at n=72
    the derivation costs more than the solve it precedes.
    """

    def __init__(self, tableau, lost_qubits, g, target_qubit=None,
                 measurements=(), solver_time=5.0, basis=None, logical_qubit=0):
        T = ta.to_gf2_tableau(tableau)
        self.n = T.shape[1] // 2
        self.T, self.xlog, self.zlog = basis if basis is not None else (
            _logical_basis(T, logical_qubit=logical_qubit))
        self.lost = sorted(int(q) for q in lost_qubits)
        self.g = g
        self.target = target_qubit
        self.measurements = [list(np.asarray(mm).ravel()) for mm in measurements]
        self.solver_time = solver_time

        self.free_tests = 0
        self.solver_tests = 0
        self.best_witness = None   # smallest viable solution seen, as (support, x, z)
        self._certified = []       # frozensets proven unavoidable
        self._avoidable = []       # (frozenset, witness) pairs proven avoidable

    # -- cache ------------------------------------------------------------
    def _cached(self, block):
        # a superset of an unavoidable block is unavoidable; a subset of an
        # avoidable block is avoidable
        for s in self._certified:
            if s <= block:
                return CERTIFIED, None
        for s, wit in self._avoidable:
            # a witness avoiding a superset avoids this block too
            if block <= s:
                return AVOIDABLE, wit
        return None, None

    # -- the test ---------------------------------------------------------
    def test(self, block, use_solver=True):
        """(verdict, witness). The witness is the full-width support of a
        solution avoiding `block`, present only when the verdict is AVOIDABLE
        and the answer came from a fresh solve."""
        block = frozenset(int(q) for q in block)
        hit, wit = self._cached(block)
        if hit is not None:
            return hit, wit

        # the anticommutation set must contain the target, so the pair acts
        # there and no solution can avoid it
        if self.target is not None and self.target in block:
            self._certified.append(block)
            return CERTIFIED, None

        lost = self.lost + sorted(block)

        # free tier: can the logicals still be cleaned off the enlarged loss set?
        self.free_tests += 1
        T_red, x_red, z_red, indices, ok = update_T_and_logi_after_loss(
            self.T, [self.xlog.copy(), self.zlog.copy()], lost)
        if not ok:
            self._certified.append(block)
            return CERTIFIED, None
        if not use_solver:
            return UNDECIDED, None

        indices = np.asarray(indices)
        target_reduced = None
        if self.target is not None:
            target_reduced = int(np.where(indices == self.target)[0][0])
        meas_red = update_measurements_after_losses(
            self.measurements, lost, 2 * self.n)

        self.solver_tests += 1
        res = gspf_ilp(T_red, x_red, z_red, meas_red, lost_qubits=[], g=self.g,
                       target_qubit=target_reduced, max_time=self.solver_time,
                       minimise_support=False)

        if res["success"]:
            # the witness is a viable solution in its own right: it names the
            # qubits worth adding to the block, and its support is a free upper
            # bound that may beat the incumbent
            wit = indices[support_qubits(res["x"], res["z"], indices.size)]
            wit = frozenset(int(q) for q in wit)
            self._avoidable.append((block, wit))
            if self.best_witness is None or len(wit) < self.best_witness[0]:
                self.best_witness = (len(wit), res["x"], res["z"])
            return AVOIDABLE, wit
        # only a proved INFEASIBLE certifies; a censored solve says nothing
        if res["status_name"] == "INFEASIBLE":
            self._certified.append(block)
            return CERTIFIED, None
        return UNDECIDED, None


def gspf_lower_bound(tableau, lost_qubits, g, target_qubit=None, measurements=(),
                     incumbent=None, max_block=None, budget=30.0, solver_time=5.0,
                     deepen=False, code_distance=None, relaxation=True,
                     coset_time=5.0, blocks=True, logical_qubit=0, rng=None,
                     verbose=False):
    """Certified lower bound on the minimum g-SPF support.

    Parameters
    ----------
    incumbent : dict or (x, z), optional
        Any viable solution -- a result from `isd_shortest_logical` or
        `generalised_spf_logical`, or a bare pair of full-width symplectic
        vectors. Supplies the block seeds and the optimality stopping rule.
        Without it every surviving qubit is a seed, which is sound but slower.
    max_block : int, optional
        Qubits a block may grow to before the seed is abandoned. Each round of
        growth costs one solver call. Left as None the only brake is `budget`,
        which is usually what you want -- a cut is as big as it needs to be,
        and capping it early throws away the seeds that were working.
    budget : float
        Wall-clock ceiling in seconds. Whatever has been certified when it runs
        out is still a valid bound; it is simply weaker.
    solver_time : float
        Per-test cap handed to CP-SAT. A censored test is discarded, not
        counted, so this trades quality and never correctness.
    deepen : bool
        After the blocks are fixed, try to certify c(B) >= 2, 3, ... on each.
        Off by default: it costs |B| tests per block per level and a cut is
        usually crossed only once.
    relaxation : bool
        Run `coset_relaxation_bound` first. It is cheap and usually much the
        stronger of the two, and if it already reaches the incumbent the
        block search is skipped entirely.
    coset_time : float
        Per-coset cap for the relaxation's three sub-solves.
    blocks : bool
        Run the block certificate. Worth keeping on: it is the only part
        that sees the g-condition, so it can certify what the relaxation,
        which drops that condition, cannot.
    code_distance : int, optional
        If given, the free `distance_bound` is taken into account as well.

    Returns
    -------
    dict with `bound` (the certificate), `upper` and `optimal`, the `blocks`
    with their weights, and test counts.
    """
    t0 = time.perf_counter()
    blocks_enabled = bool(blocks)
    rng = np.random.default_rng(rng)
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    lost = set(int(q) for q in lost_qubits)
    measurements = [np.asarray(mm).ravel() for mm in measurements]

    # `update_measurements_after_losses` refuses to drop a measured qubit, so
    # measured qubits can never enter a block; they simply never contribute
    forbidden = set(lost)
    for mm in measurements:
        forbidden |= set(int(q) for q in np.flatnonzero(mm[:n] | mm[n:]))

    # seeds --------------------------------------------------------------
    upper = None
    if incumbent is not None:
        if isinstance(incumbent, dict):
            xi, zi = incumbent.get("x"), incumbent.get("z")
        else:
            xi, zi = incumbent
        if xi is None or zi is None:
            raise ValueError("incumbent carries no solution")
        supp = [int(q) for q in support_qubits(xi, zi, n)]
        upper = len(supp)
        seeds = [q for q in supp if q not in forbidden]
    else:
        seeds = [q for q in range(n) if q not in forbidden]
    seeds = [seeds[i] for i in rng.permutation(len(seeds))]

    basis = _logical_basis(T, logical_qubit=logical_qubit)

    # relaxation first: cheap, strong, and it may settle the question outright
    sources = {}
    if code_distance is not None:
        sources["distance"] = distance_bound(code_distance, g)
    relax = None
    if relaxation:
        relax = coset_relaxation_bound(T, sorted(lost), g,
                                       target_qubit=target_qubit,
                                       measurements=measurements,
                                       coset_time=coset_time, upper=upper,
                                       basis=basis, logical_qubit=logical_qubit)
        if relax["bound"] is not None:
            sources["relaxation"] = relax["bound"]
        if verbose:
            print(f"  [relaxation] {relax['status']} -> {relax['bound']}")

    tester = _BlockTester(T, sorted(lost), g, target_qubit=target_qubit,
                          measurements=measurements, solver_time=solver_time,
                          basis=basis, logical_qubit=logical_qubit)
    blocks = []          # (frozenset, weight, tier)
    claimed = set()
    out_of_budget = [False]

    def spent():
        if time.perf_counter() - t0 > budget:
            out_of_budget[0] = True
        return out_of_budget[0]

    def bound_now():
        return max([sum(w for _, w, _ in blocks)] + list(sources.values()))

    def done():
        return spent() or (upper is not None and bound_now() >= upper)

    def claim(block, tier):
        blocks.append((frozenset(block), 1, tier))
        claimed.update(block)
        if verbose:
            print(f"  [{tier}] block {sorted(block)} certified -> bound {bound_now()}")

    # free sweep: essential qubits that need no solver at all -------------
    for q in (seeds if blocks_enabled else []):
        if done():
            break
        if tester.test([q], use_solver=False)[0] == CERTIFIED:
            claim([q], "free")

    # counterexample-guided growth ----------------------------------------
    best_other = max([0] + list(sources.values()))
    for k, seed in enumerate(seeds if blocks_enabled else []):
        if done():
            break
        if seed in claimed:
            continue
        # every future block needs an unclaimed seed of its own and this loop
        # claims at most one per iteration, so this is the most the block
        # certificate can still reach. Once the relaxation is out of reach
        # there is nothing left to buy.
        ceiling = sum(w for _, w, _ in blocks) + sum(
            1 for q in seeds[k:] if q not in claimed)
        if ceiling <= best_other:
            if verbose:
                print(f"  [blocks] ceiling {ceiling} <= {best_other}, abandoning")
            break
        block = {seed}
        seen = Counter()
        while not spent():
            verdict, witness = tester.test(block)
            if verdict == CERTIFIED:
                claim(block, f"grow{len(block)}")
                break
            if verdict == UNDECIDED or witness is None or (
                    max_block is not None and len(block) >= max_block):
                break
            # every witness must be hit, so the next qubit comes from this one;
            # anything else leaves the same witness alive
            seen.update(witness)
            pool = [q for q in witness if q not in block and q not in claimed
                    and q not in forbidden]
            if not pool:
                break                      # cannot extend without overlapping
            block.add(max(pool, key=lambda q: (seen[q], -q)))

    # raise the weight of the blocks we have ------------------------------
    if deepen and blocks_enabled:
        for j, (block, weight, tier) in enumerate(blocks):
            while weight < len(block) and not spent():
                # c(B) >= weight+1 iff L u (B \ S) is infeasible for every
                # S c B with |S| = weight
                if all(tester.test(block - set(S))[0] == CERTIFIED
                       for S in combinations(sorted(block), weight)):
                    weight += 1
                    blocks[j] = (block, weight, tier)
                    if verbose:
                        print(f"  [deepen] block {sorted(block)} -> weight {weight}")
                else:
                    break
            if upper is not None and bound_now() >= upper:
                break

    # a witness thrown off by a feasible test is itself a viable solution
    if tester.best_witness is not None and (upper is None
                                            or tester.best_witness[0] < upper):
        upper = tester.best_witness[0]

    sources["blocks"] = sum(w for _, w, _ in blocks)
    bound = max(sources.values())
    source = max(sources, key=lambda k: (sources[k], k != "blocks"))

    return {
        "bound": int(bound),
        "source": source,
        "sources": {k: int(v) for k, v in sources.items()},
        "relaxation": relax,
        "blocks": [(sorted(b), w, tier) for b, w, tier in blocks],
        "upper": upper,
        "optimal": bool(upper is not None and bound >= upper),
        "seeds": len(seeds),
        "free_tests": tester.free_tests,
        "solver_tests": tester.solver_tests,
        "out_of_budget": bool(out_of_budget[0]),
        "elapsed": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    from code_importer import bb_tableau, rotated_surface_code
    from gcd.sampling.isd import isd_shortest_logical

    cases = [("surface d=3", rotated_surface_code(3)[2], 3, 3),
             ("surface d=5", rotated_surface_code(5)[2], 3, 5),
             ("surface d=7", rotated_surface_code(7)[2], 3, 7),
             ("BB(3,6)", bb_tableau((3, 6))[2], 3, 6),
             ("BB(6,6)", bb_tableau((6, 6))[2], 3, 6)]

    print(f"{'code':<12}{'n':>4}{'bracket':>12}{'via':>12}{'time':>8}")
    for name, Traw, g, d in cases:
        T = ta.to_gf2_tableau(Traw)
        n = T.shape[1] // 2
        lost = np.flatnonzero(np.random.default_rng(0).random(n) < 0.10).tolist()

        ub = isd_shortest_logical(T, lost, g, budget=1.0, rng=0)
        if not ub["success"]:
            print(f"{name:<12}{n:>4}  no viable solution")
            continue

        lb = gspf_lower_bound(T, lost, g, incumbent=ub, budget=60.0,
                              solver_time=5.0, code_distance=d, rng=0)
        tag = "OPTIMAL" if lb["optimal"] else f"[{lb['bound']}, {lb['upper']}]"
        print(f"{name:<12}{n:>4}{tag:>12}{lb['source']:>12}"
              f"{lb['elapsed']:>7.2f}s   {lb['sources']}")
