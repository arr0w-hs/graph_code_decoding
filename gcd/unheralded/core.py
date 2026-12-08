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

The implementation is split by topic: tables, exact, unions, policies and
simulate. This module re-exports all of them (including the private helpers
that other modules use), so `from gcd.unheralded import core as U` keeps working.
"""

from .tables import (  # noqa: F401
    I_,
    X_,
    Z_,
    Y_,
    PAULI_NAME,
    UNTOUCHED,
    DEAD,
    MEAS,
    MEAS_BASIS,
    pauli_codes,
    OperatorTable,
)

from .exact import (  # noqa: F401
    _untested_union,
    exact_optimum,
)

from .policies import (  # noqa: F401
    _BasePolicy,
    _shortlist,
    FirstPolicy,
    RandomPolicy,
    MinSupportPolicy,
    LookaheadPolicy,
    _TreePolicy,
    RolloutPolicy,
    KStepLengthPolicy,
    CountPolicy,
    ImportancePolicy,
    residual_pool,
    _cap_pick,
    _refresh_table,
    RefreshPolicy,
    EscalatePolicy,
    PoolQualityPolicy,
    ExactPolicy,
)

from .unions import (  # noqa: F401
    _POP16,
    popcount,
    _coverage_pick,
    union_coverage,
    union_exact,
    union_disjoint,
    _minimal_sets,
    union_lp,
    _packing_lp,
    union_lpx,
    max_flow,
    _pack_losses,
    _greedy_disjoint,
    union_cv,
    union_strat,
)

from .simulate import (  # noqa: F401
    run_trial,
    heralded_success,
    heralded_ilp,
    sample_losses,
)
