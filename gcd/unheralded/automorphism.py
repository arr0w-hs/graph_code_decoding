"""Code automorphisms, and what the unheralded policies can do with them.

A symmetry here is a qubit permutation sigma together with one global relabelling
tau of the single-qubit Paulis (X, Y, Z), such that the pair (sigma, tau)

  - maps the stabiliser group onto itself,
  - maps the classes of the chosen logical pair onto themselves, possibly
    swapping X-bar and Z-bar, and
  - fixes the target qubit.

Such a map sends every g-SPF pair of the code to another one, with the same
support, anticommutation set and per-qubit basis up to sigma and tau. Two
measurements related by a symmetry that also fixes the *current state* -- the
measurements made so far, with their bases, and the qubits found dead -- are
therefore worth exactly the same, and a policy only has to score one of them.

Uses
----
  orbit reduction   score one representative per orbit of candidate actions.
                    With the same shortlist length a policy then covers more
                    distinct actions, or with the same coverage it scores fewer.
  table closure     add the images of every operator in a pool. A pool is a
                    random harvest and is not symmetric; orbit reduction is
                    exact only on a symmetric table, and closing it also
                    enlarges the pool for free.

How much there is to use
------------------------
Measured: crazy_graph(2,3), (2,5), (3,3) have 8, 32 and 72 symmetries, and fixing
the output node costs none of them. The rotated surface code has 4 (the 180
degree rotation, and the diagonal reflections combined with exchanging X and Z),
all lost when the target is a corner qubit and all kept when it is the centre.
The bivariate-bicycle codes' translations preserve the stabiliser group but mix
the encoded qubits, so they are not symmetries of a single logical pair; BB(3,6)
has none left.

Finding them
------------
Candidates are the automorphisms of the Tanner graph -- qubits and generators,
edges coloured by the Pauli the generator applies -- computed with networkx's
VF2 matcher once per Pauli relabelling; each is then checked algebraically. This
finds every symmetry that maps the given generating set onto itself, which
covers the codes here, but can miss one that maps generators to products of
generators.
"""

import itertools

import numpy as np
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher

import tableau as ta
import stabiliser_code as sc
from gcd.sampling.isd import rref_gf2

_RELABELS = list(itertools.permutations((1, 2, 3)))   # images of the codes X=1, Z=2, Y=3


def _paulis(V, n):
    V = np.atleast_2d(V)
    return (V[:, :n] + 2 * V[:, n:]).astype(np.uint8)


def apply_symmetry(V, n, sigma, tau):
    """Image of symplectic rows V under qubit permutation sigma, Pauli relabel tau."""
    P = _paulis(V, n)
    lut = np.array([0, *tau], dtype=np.uint8)
    Q = np.zeros_like(P)
    Q[:, sigma] = lut[P]
    return np.hstack([Q & 1, Q >> 1]).astype(np.uint8)


def _rank(M):
    return rref_gf2(M)[0].shape[0]


def code_automorphisms(tableau, target_qubit=None, logical_qubit=0, cap=20000):
    """Every symmetry (sigma, tau) of the code's g-SPF pairs that fixes the target.

    `cap` bounds the Tanner-graph isomorphisms enumerated per relabelling; it is
    a guard against pathological symmetry, and none of the codes here reach it.
    The identity is always included.
    """
    T = ta.to_gf2_tableau(tableau)
    T, xl, zl = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
    T = np.asarray(T, dtype=np.uint8)
    x0 = np.asarray(ta.to_gf2_tableau(xl)).ravel().astype(np.uint8)
    z0 = np.asarray(ta.to_gf2_tableau(zl)).ravel().astype(np.uint8)
    n = T.shape[1] // 2
    P = _paulis(T, n)
    r0 = _rank(T)

    def tanner(tau):
        G = nx.Graph()
        for q in range(n):
            G.add_node(("q", q), kind="q", tgt=(q == target_qubit))
        for i in range(P.shape[0]):
            G.add_node(("c", i), kind="c", tgt=False)
            for q in np.nonzero(P[i])[0]:
                c = int(P[i, q])
                G.add_edge(("q", int(q)), ("c", i), col=tau[c - 1])
        return G

    def in_class(v, w):
        return _rank(np.vstack([T, v ^ w])) == r0

    G0 = tanner((1, 2, 3))
    found, seen = [], set()
    for tau in _RELABELS:
        # an isomorphism from the recoloured graph to the original is a sigma
        # for which (sigma, tau) maps the generators onto generators
        gm = GraphMatcher(tanner(tau), G0,
                          node_match=lambda a, b: (a["kind"] == b["kind"]
                                                   and a["tgt"] == b["tgt"]),
                          edge_match=lambda a, b: a["col"] == b["col"])
        for count, m in enumerate(gm.isomorphisms_iter()):
            if count >= cap:
                break
            sigma = np.empty(n, dtype=np.int64)
            for (kind, i), (_, j) in m.items():
                if kind == "q":
                    sigma[i] = j
            key = (sigma.tobytes(), tau)
            if key in seen:
                continue
            seen.add(key)
            if _rank(np.vstack([T, apply_symmetry(T, n, sigma, tau)])) != r0:
                continue
            xi = apply_symmetry(x0, n, sigma, tau)[0]
            zi = apply_symmetry(z0, n, sigma, tau)[0]
            if ((in_class(xi, x0) and in_class(zi, z0))
                    or (in_class(xi, z0) and in_class(zi, x0))):
                found.append((sigma.copy(), tau))
    return found


class Symmetry:
    """A code's symmetry group, in the form the policies consume.

    perm  (G, n)  sigma of each element
    lut   (G, 4)  Pauli relabel of each element, indexed by code (0=I unchanged)
    """

    def __init__(self, autos, n):
        self.n = n
        if not autos:
            autos = [(np.arange(n), (1, 2, 3))]
        self.perm = np.array([s for s, _ in autos], dtype=np.int64)
        self.lut = np.array([[0, *t] for _, t in autos], dtype=np.uint8)

    @classmethod
    def of_code(cls, tableau, target_qubit=None, logical_qubit=0):
        T = ta.to_gf2_tableau(tableau)
        n = T.shape[1] // 2
        return cls(code_automorphisms(T, target_qubit, logical_qubit), n)

    def __len__(self):
        return int(self.perm.shape[0])

    def fixing(self, measured, dead_mask):
        """Indices of the elements that fix the state: dead qubits map to dead
        qubits, and each measurement to a measurement in the image basis."""
        ok = np.ones(len(self), dtype=bool)
        dead = np.nonzero(dead_mask)[0]
        if dead.size:
            ok &= dead_mask[self.perm[:, dead]].all(axis=1)
        if measured:
            code = np.zeros(self.n, dtype=np.uint8)
            for q, P in measured.items():
                code[q] = P
            qs = np.fromiter(measured, dtype=np.int64)
            img = self.lut[np.arange(len(self))[:, None], code[qs][None, :]]
            ok &= (code[self.perm[:, qs]] == img).all(axis=1)
        return np.nonzero(ok)[0]

    def orbit_representatives(self, acts, measured, dead_mask):
        """Keep one action per orbit of the state's stabiliser subgroup.

        `acts` maps (q, P) to the operators offering it, as `actions` returns.
        The representative is the orbit's least (q, P), and it keeps its own
        operator list. Exact only on a table closed under the group (`close`).
        """
        els = self.fixing(measured, dead_mask)
        if els.size <= 1:
            return acts
        keep = {}
        done = set()
        for a in sorted(acts):
            if a in done:
                continue
            q, P = a
            orbit = set(zip(self.perm[els, q].tolist(),
                            self.lut[els, P].tolist()))
            done |= orbit
            keep[a] = acts[a]
        return keep

    def close(self, table):
        """`table` plus the images of all its operators under the group.

        Operators are identified by (support, anticommutation set, basis), which
        is all any policy or the simulation reads. The original rows are kept
        as they are, duplicates included, and only images not already present
        are appended -- so on a table that is already closed, such as one from
        `enumerate_all`, this returns the same operators in the same order.
        """
        from gcd.unheralded.core import OperatorTable

        def keys(t):
            return np.hstack([t.supp, t.anti, t.basis]).astype(np.uint8)

        n = self.n
        seen = {row.tobytes() for row in keys(table)}
        new_x, new_z = [], []
        for sigma, lut in zip(self.perm, self.lut):
            tau = tuple(int(c) for c in lut[1:])
            img = OperatorTable(apply_symmetry(table.xs, n, sigma, tau),
                                apply_symmetry(table.zs, n, sigma, tau),
                                n, table.g, table.target)
            for i, row in enumerate(keys(img)):
                k = row.tobytes()
                if k not in seen:
                    seen.add(k)
                    new_x.append(img.xs[i])
                    new_z.append(img.zs[i])
        if not new_x:
            return table.copy()
        return OperatorTable(np.vstack([table.xs, np.array(new_x)]),
                             np.vstack([table.zs, np.array(new_z)]),
                             n, table.g, table.target)
