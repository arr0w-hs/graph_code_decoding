"""Adaptive g-SPF measurement sequences.

Tracks how the *minimal-support* logical pair evolves while a graph state or code
is measured out one qubit at a time.

The protocol
------------
At every step the minimal-support g-SPF logical pair (X, Z) is recomputed from the
current constraints, and the next qubit to measure is taken from *that* pair's
support. So the measurement pattern is not fixed up front: it is re-derived from
the shortest available logical operators after every outcome.

One step is:

1. Solve for the minimum-support pair (X, Z) subject to the constraints
   accumulated so far -- zero support on lost qubits, commutation with every
   measurement already performed, and the g-SPF anticommutation budget.
2. Split the support of that pair into

   * **anticommutation qubits** -- the (odd, <= g) qubits where X and Z
     anticommute. This is where the encoded qubit still lives, so these are
     never measured. When a target qubit is set, the ILP forces it into this set.
   * **measurable qubits** -- everything else in the support. There X and Z
     commute, so their restrictions to that qubit are either equal or one is
     the identity, and the non-identity one is the single-qubit basis to
     measure in.

3. Pick one measurable qubit and attempt the measurement. It either

   * **succeeds** -- the single-qubit Pauli is appended to ``measurements``, and
     every future logical must commute with it; or
   * **fails** -- the qubit is lost, appended to ``lost_qubits``, and every
     future logical must avoid it entirely.

4. Repeat until nothing measurable is left (the sequence completed: all that
   remains is the anticommutation set) or the solver reports that no feasible
   logical survives (the encoded information was destroyed).

Because constraints only ever accumulate, the feasible set shrinks monotonically
and the minimal support can only grow or stay flat. The interesting signal is
therefore *where* it jumps: a successful measurement usually costs nothing, while
a loss can force the operator to reroute onto a longer path.

Both logicals commute with every recorded measurement, so a qubit measured in
basis ``P`` can only ever carry ``I`` or ``P`` in a later logical -- it is never
re-measured, and ``run_measurement_sequence`` asserts that invariant.

Degenerate minima
-----------------
A code typically has many distinct logical pairs of the same minimal support, and
CP-SAT returns whichever it finds first. Re-solving from scratch after every
outcome therefore tends to hop between equivalent optima: the operator abandons
the qubit just measured, routes around it, and the measurement is wasted. On a
lossless crazy_graph(2,3) run that turns a support-4 operator into six
measurements instead of three.

``tie_break="incumbent"`` (the default) fixes this without changing what
"shortest" means. Every step still re-solves for the true minimum; the previous
operator is simply kept when it is still feasible and still ties that minimum.
After a successful measurement the incumbent always qualifies -- the basis was
read off the incumbent itself, so it commutes with it -- and after a loss it
never does, because we only ever measure qubits in its support. The result is a
sequence that commits to a path and re-routes exactly when loss forces it to.
Pass ``tie_break="solver"`` to watch the raw churn instead.
"""

import numpy as np

import tableau as ta
from generalised_spf import generalised_spf_logical
from gspf_tests import test_gspf

# Single-qubit Pauli as an (x, z) bit pair, matching the [X | Z] tableau layout.
PAULI_NAME = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}


def pauli_at(operator, qubit, num_qubits):
    """The single-qubit Pauli that `operator` acts with on `qubit`, as (x, z)."""
    op = np.asarray(operator).ravel()
    return int(op[qubit]), int(op[qubit + num_qubits])


def anticommuting_qubits(x_logical, z_logical):
    """Qubits where the two logicals anticommute -- where the encoded qubit lives.

    The g-SPF constraint keeps this set odd-sized and no larger than g, and forces
    the target qubit into it when one is set.
    """
    return sorted(ta.qubit_wise_commutation(np.asarray(x_logical).ravel(),
                                            np.asarray(z_logical).ravel()))


def logical_support(x_logical, z_logical, num_qubits):
    """Qubits carried by either logical."""
    x = np.asarray(x_logical).ravel()
    z = np.asarray(z_logical).ravel()
    return {q for q in range(num_qubits)
            if x[q] or x[q + num_qubits] or z[q] or z[q + num_qubits]}


def measurement_basis(x_logical, z_logical, qubit, num_qubits):
    """Single-qubit Pauli to measure `qubit` in, or None if it is not measurable.

    Returns None when the qubit is outside the support, or when the two logicals
    anticommute there (that qubit carries the encoded information).

    Where they commute, the two restrictions are either equal or one is the
    identity -- those are the only commuting pairs of single-qubit Paulis -- so
    the non-identity one is the unique basis both logicals commute with.
    """
    xp = pauli_at(x_logical, qubit, num_qubits)
    zp = pauli_at(z_logical, qubit, num_qubits)

    if xp == (0, 0) and zp == (0, 0):
        return None
    if (xp[0] * zp[1] + xp[1] * zp[0]) % 2:      # anticommute here
        return None
    if xp == (0, 0):
        return zp
    if zp == (0, 0):
        return xp
    assert xp == zp, (
        f"commuting single-qubit Paulis on qubit {qubit} must be equal, "
        f"got {PAULI_NAME[xp]} and {PAULI_NAME[zp]}")
    return xp


def single_qubit_measurement(pauli, qubit, num_qubits):
    """A single-qubit Pauli measurement as a length-2n [X | Z] row."""
    vec = np.zeros(2 * num_qubits, dtype=int)
    vec[qubit], vec[qubit + num_qubits] = pauli
    return vec.tolist()


def logical_is_feasible(tableau, x_logical, z_logical, measurements, lost_qubits,
                        g, target_qubit=None):
    """Whether (X, Z) is a valid g-SPF pair under the current constraints.

    `test_gspf` covers stabiliser commutation, measurement commutation, lost-qubit
    overlap, and that the two logicals anticommute overall -- but it does *not*
    enforce the g budget (`x_and_z_logical_anticommutation` only prints when the
    count exceeds g, it never records a failure) and knows nothing about the
    target qubit. Both are checked here, so this is strictly stronger than
    `test_gspf` alone.
    """
    if not test_gspf(tableau, x_logical, z_logical, measurements, lost_qubits, g=g):
        return False
    anti = anticommuting_qubits(x_logical, z_logical)
    if len(anti) > g or len(anti) % 2 == 0:
        return False
    if target_qubit is not None and target_qubit not in anti:
        return False
    return True


def _pick(measurable, policy, rng):
    if callable(policy):
        return policy(measurable)
    if policy == "first":
        return measurable[0]
    if policy == "last":
        return measurable[-1]
    if policy == "random":
        return int(rng.choice(measurable))
    raise ValueError(f"unknown selection policy {policy!r}")


def run_measurement_sequence(tableau, g, target_qubit=None, loss_prob=0.0,
                             outcomes=None, rng=None, select="first",
                             tie_break="incumbent", max_steps=None, max_time=60.0,
                             logical_qubit=0, verbose=False):
    """Measure a code out adaptively, re-deriving the minimal logical each step.

    Parameters
    ----------
    tableau : array
        Stabiliser tableau, column layout [X | Z].
    g : int
        The g in g-SPF: the anticommutation budget.
    target_qubit : int, optional
        Readout qubit. The ILP forces it into the anticommutation set, so it is
        never measured and never lost.
    loss_prob : float
        Probability that a measurement attempt fails and the qubit is lost.
        Ignored for steps covered by `outcomes`.
    outcomes : sequence of bool, optional
        Scripted outcomes (True = measured, False = lost), for reproducible runs.
        Once exhausted, remaining steps fall back to `loss_prob`.
    rng : numpy Generator or int, optional
        Randomness for loss sampling and the "random" selection policy.
    select : {"first", "last", "random"} or callable
        Which measurable qubit to take next from the current minimal support.
        A callable receives the sorted list of measurable qubits.
    tie_break : {"incumbent", "solver"}
        How to break ties between equally-short logicals. "incumbent" keeps the
        previous operator whenever it is still feasible and still ties the new
        minimum, so the sequence commits to a path and only reroutes when loss
        forces it. "solver" takes whatever CP-SAT returns each step, which hops
        between degenerate optima and wastes measurements. See module docstring.
    max_steps : int, optional
        Stop after this many measurement attempts.
    max_time : float
        CP-SAT time cap per solve. A censored solve returns FEASIBLE rather than
        OPTIMAL, so its support is an upper bound -- check the `status` column.
    logical_qubit : int
        Which encoded qubit to protect when k > 1.
    verbose : bool
        Print a line per step.

    Returns
    -------
    dict with keys:
        history : list of per-step dicts (one row per solve; the last row is the
            terminal state and has measured_qubit=None)
        status : "complete" | "failed" | "max_steps"
        measurements, lost_qubits, measured : the final constraint state
        num_measured, num_lost, steps
    """
    T = ta.to_gf2_tableau(tableau)
    num_qubits = T.shape[1] // 2
    rng = np.random.default_rng(rng)
    scripted = list(outcomes) if outcomes is not None else []

    measurements = []       # length-2n rows, one per successful measurement
    lost_qubits = []        # qubit indices that failed to measure
    measured = {}           # qubit -> (x, z) basis it was measured in

    if tie_break not in ("incumbent", "solver"):
        raise ValueError(f"unknown tie_break {tie_break!r}")

    history = []
    prev_x = prev_z = prev_support = None
    status = None
    step = 0

    while True:
        res, early, _ = generalised_spf_logical(
            T, measurements, lost_qubits, g, target_qubit=target_qubit,
            minimise_support=True, max_time=max_time, logical_qubit=logical_qubit)

        row = {"step": step, "num_measured": len(measured), "num_lost": len(lost_qubits),
               "success": bool(res["success"]), "status": res.get("status_name"),
               "early_stop": bool(early)}

        if not res["success"]:
            row.update({"min_support": None, "support_total": None,
                        "support_remaining": None, "anticommuting": None,
                        "held_incumbent": None, "rerouted": None, "verified": None,
                        "measured_qubit": None, "basis": None, "outcome": None,
                        "x": None, "z": None, "x_pauli": None, "z_pauli": None})
            history.append(row)
            status = "failed"
            if verbose:
                reason = "information destroyed" if early else res.get("status_name")
                print(f"step {step}: no feasible logical -- {reason}")
            break

        x = np.asarray(res["x"]).ravel().astype(int)
        z = np.asarray(res["z"]).ravel().astype(int)
        min_support = len(logical_support(x, z, num_qubits))

        # Keep the committed operator when it still ties the fresh minimum, so
        # the sequence does not hop between degenerate optima and throw away the
        # measurement it just made.
        held = (tie_break == "incumbent"
                and prev_x is not None
                and len(prev_support) <= min_support
                and logical_is_feasible(T, prev_x, prev_z, measurements,
                                        lost_qubits, g, target_qubit))
        if held:
            x, z = prev_x, prev_z

        verified = logical_is_feasible(T, x, z, measurements, lost_qubits, g,
                                       target_qubit)
        anti = set(anticommuting_qubits(x, z))
        support = logical_support(x, z, num_qubits)

        # A logical may keep support on an already-measured qubit, but only in the
        # basis it was measured in -- anything else would fail to commute with it.
        for q, basis in measured.items():
            here = pauli_at(x, q, num_qubits), pauli_at(z, q, num_qubits)
            assert all(p in ((0, 0), basis) for p in here), (
                f"logical disagrees with the measurement on qubit {q}")

        measurable = sorted(support - anti - set(measured))
        if target_qubit is not None:
            measurable = [q for q in measurable if q != target_qubit]

        row.update({
            "min_support": min_support,
            "support_total": len(support),
            "support_remaining": len(measurable),
            "anticommuting": sorted(anti),
            "held_incumbent": held,
            "rerouted": None if prev_support is None else support != prev_support,
            "verified": verified,
            "x": x, "z": z,
            "x_pauli": ta.tableau2paulistring(x),
            "z_pauli": ta.tableau2paulistring(z),
        })
        prev_x, prev_z, prev_support = x, z, support

        if not measurable:
            row.update({"measured_qubit": None, "basis": None, "outcome": None})
            history.append(row)
            status = "complete"
            if verbose:
                print(f"step {step}: done -- logical lives on {sorted(anti)}")
            break

        if max_steps is not None and step >= max_steps:
            row.update({"measured_qubit": None, "basis": None, "outcome": None})
            history.append(row)
            status = "max_steps"
            break

        qubit = _pick(measurable, select, rng)
        basis = measurement_basis(x, z, qubit, num_qubits)
        ok = bool(scripted.pop(0)) if scripted else bool(rng.random() >= loss_prob)

        if ok:
            measurements.append(single_qubit_measurement(basis, qubit, num_qubits))
            measured[qubit] = basis
        else:
            lost_qubits.append(qubit)

        row.update({"measured_qubit": qubit, "basis": PAULI_NAME[basis],
                    "outcome": "measured" if ok else "lost"})
        history.append(row)

        if verbose:
            print(f"step {step}: support {len(support)} "
                  f"({len(measurable)} left) -> measure {PAULI_NAME[basis]}{qubit} "
                  f"-> {'ok' if ok else 'LOST'}")

        step += 1

    return {"history": history, "status": status, "measurements": measurements,
            "lost_qubits": lost_qubits, "measured": measured,
            "num_measured": len(measured), "num_lost": len(lost_qubits),
            "steps": len(history) - 1}


if __name__ == "__main__":
    import networkx as nx
    import stabiliser_code as sc
    from spf_graphs import crazy_graph

    graph = crazy_graph(2, 3)
    adj = (np.asarray(graph, dtype=np.uint16) if not hasattr(graph, "nodes")
           else nx.to_numpy_array(graph, nodelist=sorted(graph.nodes()),
                                  dtype=np.uint16))
    _, _, T = sc.create_graph_code(adj, code_node=0)
    T = ta.to_gf2_tableau(T)
    n = T.shape[1] // 2

    print(f"crazy_graph(2,3): n = {n}, target = {n - 1}\n")
    out = run_measurement_sequence(T, g=2, target_qubit=n - 1, loss_prob=0.25,
                                   rng=3, verbose=True)
    print(f"\nstatus={out['status']} measured={out['num_measured']} "
          f"lost={out['num_lost']}")
