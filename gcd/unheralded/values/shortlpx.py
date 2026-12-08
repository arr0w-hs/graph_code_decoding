"""lpx restricted to the short routes.

`window=k`: only minimal requirement sets with |R| <= min |R| + k.
`count=K`:  only the K lightest minimal requirement sets.
Applied to every value the policy takes, the stop value included. Both are
still certified lower bounds on U (a subfamily survives less often).
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR


class ShortLpxPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, window=None, count=None, **kw):
        self.window, self.count = window, count
        super().__init__(table, *a, value="lpx", **kw)

    def _value(self, r, p):
        if r.size == 0:
            return 0.0
        m = U._minimal_sets(r)
        if (m == 0).any():
            return 1.0
        w = U.popcount(m)
        if self.window is not None:
            m = m[w <= w.min() + self.window]
        if self.count is not None:
            m = m[np.argsort(w if self.window is None else U.popcount(m), kind="stable")[:self.count]]
        return U.union_lpx(m, p)
