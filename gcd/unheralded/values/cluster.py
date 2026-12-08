"""Compatible-cluster value: survival of a basis-consistent family of routes.

Two routes are compatible if on every untouched qubit they share they carry
the same single-qubit Pauli (or both anticommute there, so both need it left
unmeasured). For a pairwise compatible family the policy "measure the union of
their supports in the agreed bases" succeeds exactly when some route of the
family survives, so U(family) is an *achievable* success probability:

    max over compatible families F of U(F)  <=  V*(state)  <=  U(pool).

The value builds a few families greedily (coverage pick restricted to routes
compatible with everything picked so far, one family per seed among the
lightest routes) and scores each by exact inclusion-exclusion over its <= m
members, so it is a certified lower bound on the optimal value, not just on U.
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR


class ClusterPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, seeds=4, cm=12, cscan=128, **kw):
        self.seeds, self.cm, self.cscan = seeds, cm, cscan
        super().__init__(table, *a, value="lpx", **kw)

    def _build(self):
        super()._build()
        t = self.table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        keep = np.ones(t.n, bool)
        if t.target is not None:
            keep[t.target] = False
        planes = []
        for b in (1, 2, 3):
            planes.append(t.supp & ~t.anti & (t.basis == b) & keep)
        planes.append(t.anti & keep)
        self.planes = np.stack([(pl.astype(np.int64) * bit).sum(axis=1) for pl in planes])
        self.sup0 = np.bitwise_or.reduce(self.planes, axis=0)

    def cluster_value(self, live, clear, p):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return 0.0
        r = self.req0[idx] & ~clear
        w = U.popcount(r)
        if (w == 0).any():
            return 1.0
        order = np.argsort(w, kind="stable")[:self.cscan]
        idx, R, w = idx[order], r[order], w[order]
        pl = self.planes[:, idx] & ~clear                      # (4, s)
        sup = self.sup0[idx] & ~clear
        shared = sup[:, None] & sup[None, :]
        conflict = np.zeros(shared.shape, bool)
        for b in range(4):
            conflict |= ((pl[b][:, None] ^ pl[b][None, :]) & shared) != 0
        comp = ~conflict
        q = 1.0 - p
        best, seen = 0.0, set()
        for s in range(len(R)):
            if len(seen) >= self.seeds:
                break
            if int(R[s]) in seen:
                continue
            seen.add(int(R[s]))
            allowed = comp[s].copy()
            gain = q ** w.astype(float)
            picked = [s]
            gain *= 1.0 - q ** U.popcount(R[s] & ~R).astype(float)
            gain[s] = -1.0
            while len(picked) < self.cm:
                g = np.where(allowed, gain, -1.0)
                i = int(np.argmax(g))
                if g[i] <= 0.0:
                    break
                picked.append(i)
                allowed &= comp[i]
                gain *= 1.0 - q ** U.popcount(R[i] & ~R).astype(float)
                gain[i] = -1.0
            v = U.union_exact(R[picked], p, m=self.cm)
            best = max(best, v)
        return best

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.cluster_value(live, clear, p)
        return super()._branch_value(live, clear, p, depth)
