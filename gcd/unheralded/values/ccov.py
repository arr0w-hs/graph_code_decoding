"""Conflict-discounted coverage: cov with an extra factor lam per conflicting pick.

`union_coverage` sums greedy gains

    gain(R) = (1-p)^|R| * prod_{picked S} (1 - (1-p)^{|S minus R|}).

Here every picked S that *conflicts* with R (a shared untouched qubit where
they need different Paulis, or one anticommutes) multiplies R's gain by a
further lam in [0, 1]. lam = 1 is exactly cov; lam = 0 credits R with nothing
once it conflicts with a picked route, close to a single compatible cluster.
If cov's advantage on the large codes is that it discounts conflict-prone
overlap, some lam < 1 should do better. The stop value stays cov's (finished
routes need no further commitments).
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR


class ConflictCovPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, clam=0.5, cm=16, cscan=128, **kw):
        self.clam, self.cm, self.cscan = clam, cm, cscan
        super().__init__(table, *a, value="cov", **kw)

    def _build(self):
        super()._build()
        t = self.table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        keep = np.ones(t.n, bool)
        if t.target is not None:
            keep[t.target] = False
        planes = [t.supp & ~t.anti & (t.basis == b) & keep for b in (1, 2, 3)]
        planes.append(t.anti & keep)
        self.planes = np.stack([(pl.astype(np.int64) * bit).sum(axis=1) for pl in planes])
        self.sup0 = np.bitwise_or.reduce(self.planes, axis=0)

    def ccov(self, live, clear, p):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return 0.0
        r = self.req0[idx] & ~clear
        w = U.popcount(r)
        if (w == 0).any():
            return 1.0
        order = np.argsort(w, kind="stable")[:self.cscan]
        idx, R, w = idx[order], r[order], w[order]
        pl = self.planes[:, idx] & ~clear
        sup = self.sup0[idx] & ~clear
        shared = sup[:, None] & sup[None, :]
        conflict = np.zeros(shared.shape, bool)
        for b in range(4):
            conflict |= ((pl[b][:, None] ^ pl[b][None, :]) & shared) != 0
        q = 1.0 - p
        gain = q ** w.astype(float)
        total = 0.0
        for _ in range(self.cm):
            i = int(np.argmax(gain))
            if gain[i] <= 0.0:
                break
            total += gain[i]
            gain *= (1.0 - q ** U.popcount(R[i] & ~R).astype(float)) * np.where(conflict[i], self.clam, 1.0)
            gain[i] = -1.0
        return float(min(total, 1.0))

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.ccov(live, clear, p)
        return super()._branch_value(live, clear, p, depth)
