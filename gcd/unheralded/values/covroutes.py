"""cov's routes, valued exactly: separates route selection from cov's estimator.

cov picks up to 16 routes by `_coverage_pick` (from the 128 lightest) and sums
their factorised gains. Here the same picked routes are valued by
  "u16":   their exact union survival (inclusion-exclusion over all 2^16 subsets)
  "lpx16": union_lpx on them (packing LP, or exact union of 12 of them).
Both are certified lower bounds on U. Applied to every value the policy takes.
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR


class CovRoutesPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, how="u16", **kw):
        self.how = how
        super().__init__(table, *a, value="cov", **kw)

    def _value(self, r, p):
        if r.size == 0:
            return 0.0
        w = U.popcount(r)
        if (w == 0).any():
            return 1.0
        picked = U._coverage_pick(r, w, p, 16, 128)
        if self.how == "u16":
            return U.union_exact(picked, p, m=16)
        return U.union_lpx(picked, p)
