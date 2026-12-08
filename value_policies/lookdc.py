"""Lookahead on V_dc: children valued by T^(k-1) V, V = max(stop, V_dc fresh, V_dc inherited).

T is the Bellman operator over the inner actions (all of them, or `inner_top`
by lightest offering route) plus stopping. A branch inherits the route set S of
the branch above it, restricted to its live routes, and takes the better of
V_dc on that set and on a fresh coverage pick. Continuing the parent's
fallback policy is then always available, so V <= TV, and every T^j V is a
lower bound on V* that does not decrease with j (up to the inner shortlist and
the lpx stop value). With k = 2 the children of a decision are worth T V.
On the small codes TV closes about 80% of V_dc's slack and T^2 V about 96%.
"""
import numpy as np

from . import vdcfast


class LookDcPolicy(vdcfast.FastDcPolicy):
    def __init__(self, table, *a, k=2, inner_top=10, **kw):
        super().__init__(table, *a, k=min(k, 2), inner_top=inner_top, **kw)
        self.k = k                                 # the base class only accepts 1 or 2
        self._look_cache = {}

    def _sync(self):
        if len(self.table) != getattr(self, "_size", -1):
            self._look_cache = {}
        super()._sync()

    def _look(self, live, clear, p, depth, inh):
        """(T^(depth-1) V)(branch), and the route set behind its V."""
        if not live.any():
            return 0.0, ()
        key = (int(clear), live.tobytes(), p, depth, inh)
        hit = self._look_cache.get(key)
        if hit is not None:
            return hit
        done = live & ((self.need0 & ~clear) == 0)
        best = self._value((self.req0 & ~clear)[done], p) if done.any() else 0.0
        v = self.vdc(live, clear, p)
        S = tuple(int(i) for i in self.last_sel)
        best = max(best, v)
        if inh:
            vi = self.vdc(live, clear, p, sel=list(inh))
            if vi > best:
                best, S = vi, tuple(int(i) for i in self.last_sel)
        if depth >= 2 and best < 1.0:
            for (q, P) in self._inner_actions(live, clear):
                la, ld = self._branches(live, q, P)
                c2 = clear | np.int64(1 << q)
                Q = (1.0 - p) * self._look(la, c2, p, depth - 1, S)[0] + p * self._look(ld, c2, p, depth - 1, S)[0]
                if Q > best:
                    best = Q
        if len(self._look_cache) > 500000:
            self._look_cache.clear()
        self._look_cache[key] = (best, S)
        return best, S

    def _branch_value(self, live, clear, p, depth):
        return self._look(live, clear, p, depth, ())[0]
