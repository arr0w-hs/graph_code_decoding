"""Operator tables: g-SPF pairs with their per-qubit data, and the state codes."""

import numpy as np

import stabiliser_code as sc
import tableau as ta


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
