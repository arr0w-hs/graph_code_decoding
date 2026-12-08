"""Simulation: running a policy on a loss vector, heralded references, loss sampling."""

import contextlib
import io

import numpy as np

import stabiliser_code as sc
import tableau as ta
from generalised_spf import generalised_spf_logical, gspf_ilp


def run_trial(table, policy, loss_vector, p, max_steps=None, trust_output=True,
              rng=None):
    """One sequence. Returns a dict with `success` and the step count.

    `loss_vector` is the ground truth, drawn once per trial so that every policy
    sees the same losses (common random numbers). A qubit's entry is revealed
    only when the policy attempts to measure it.

    Under `trust_output=False` a finishable operator is not necessarily worth
    stopping at: its anticommutation qubits are never tested, and measuring on
    towards an operator with fewer of them can be better. A policy with a
    `stop(measured, dead_mask, live, p)` method is asked whether to stop each
    time something is finishable, and the run is scored on what is finishable
    when it stops (or runs out of actions). Without the method it stops at the
    first finishable operator, as before.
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

        def finish(reason):
            ok = True
            if not trust_output:
                # the anticommutation set is never measured, so never tested:
                # whether the run really succeeded depends on ground truth the
                # policy could not have seen. Any finishable operator will do.
                idx = np.nonzero(live)[0][np.nonzero(done)[0]]
                ok = False
                for k in sorted(idx, key=lambda k: int(table.anti[k].sum())):
                    need = table.anti[k] & ~meas_mask
                    if table.target is not None:
                        need = need.copy(); need[table.target] = False
                    if not (need & loss).any():
                        ok = True
                        break
            return {"success": bool(ok), "steps": steps, "reason": reason,
                    "measured": measured, "dead": np.nonzero(dead_mask)[0].tolist()}

        if done.any():
            stop = getattr(policy, "stop", None)
            if trust_output or stop is None or stop(measured, dead_mask, live, p):
                return finish("complete")
            # deciding may have searched the residual code and grown the
            # table, which would leave `live` a mask over the old table
            live = table.compatible(measured, dead_mask)

        if steps >= max_steps:
            if done.any():
                return finish("complete")
            return {"success": False, "steps": steps, "reason": "max steps",
                    "measured": measured, "dead": np.nonzero(dead_mask)[0].tolist()}

        a = policy.choose(measured, dead_mask, live, p)
        if a is None:
            if done.any():
                return finish("complete")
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
    from .exact import exact_optimum
    from .policies import LookaheadPolicy, MinSupportPolicy, FirstPolicy
    from .tables import OperatorTable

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
