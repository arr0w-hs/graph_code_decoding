"""How much does recombining pool halves add?

From a pool of g-SPF pairs (x_i, z_i), every (x_a, z_b) with x_a, z_b taken
from any pairs is a valid pair iff they anticommute on at most g qubits (they
anticommute globally, being logical X and Z, so the count is odd) and commute
qubitwise elsewhere -- which for single-qubit Paulis is the same as a zero
symplectic product per qubit. Counts the new pairs, their lengths, and the
initial-state cov / lpx of the pool with and without them.
"""
import sys
import numpy as np

from gcd.unheralded import study as ST
from gcd.unheralded import core as U


def pack(v, n):
    bit = (1 << np.arange(n, dtype=np.int64))
    return (v[:, :n].astype(np.int64) * bit).sum(axis=1), (v[:, n:].astype(np.int64) * bit).sum(axis=1)


def recombine(tab, g):
    n = tab.n
    xs, xi = np.unique(tab.xs, axis=0, return_index=True)
    zs, zi = np.unique(tab.zs, axis=0, return_index=True)
    xX, xZ = pack(xs, n)
    zX, zZ = pack(zs, n)
    anti = (xX[:, None] & zZ[None, :]) ^ (xZ[:, None] & zX[None, :])
    na = U.popcount(anti)
    ok = (na <= g) & (na % 2 == 1)
    a, b = np.nonzero(ok)
    # which combinations are already pairs in the pool
    have = set(zip(map(bytes, tab.xs), map(bytes, tab.zs)))
    new = np.array([(bytes(xs[i]), bytes(zs[j])) not in have for i, j in zip(a, b)], bool)
    return xs, zs, a[new], b[new], len(a)


if __name__ == "__main__":
    g = ST.G
    for code in sorted(ST.large_codes()):
        tab = ST._load_table(code, g)
        xs, zs, a, b, nvalid = recombine(tab, g)
        aug = U.OperatorTable(np.vstack([tab.xs, xs[a]]), np.vstack([tab.zs, zs[b]]), tab.n, g, None)
        w0, w1 = tab.weights, aug.weights[len(tab):]
        line = (f"{code:16s} pool {len(tab):5d} | distinct x {len(xs):4d} z {len(zs):4d} | valid combos {nvalid:7d}, "
                f"new {len(a):7d} | min weight pool {w0.min():2d} new {w1.min() if len(w1) else -1:2d}; "
                f"new shorter than pool's max {int((w1 < w0.max()).sum()) if len(w1) else 0}, "
                f"at pool min {int((w1 == w0.min()).sum()) if len(w1) else 0} (pool has {int((w0 == w0.min()).sum())})")
        print(line, flush=True)
        bit = (1 << np.arange(tab.n, dtype=np.int64))
        r0 = (tab.supp.astype(np.int64) * bit).sum(axis=1)
        r1 = (aug.supp.astype(np.int64) * bit).sum(axis=1)
        m0, m1 = U._minimal_sets(r0).size, U._minimal_sets(r1).size
        vals = []
        for p in (0.1, 0.2, 0.3):
            vals.append(f"p={p}: cov {U.union_coverage(r0, p):.4f}->{U.union_coverage(r1, p):.4f} "
                        f"lpx {U.union_lpx(r0, p):.4f}->{U.union_lpx(r1, p):.4f}")
        print(f"{'':16s} minimal requirement sets {m0} -> {m1};  " + " | ".join(vals), flush=True)
