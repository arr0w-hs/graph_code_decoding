"""Depth-k expectimax rollout: the k=2 "best inner" policy generalised.

A branch at depth d > 1 is worth the best of: the stop value of its finished
routes, and over its inner actions (cut to `inner_top` by their lightest
offering route) (1-p) * value(alive child, d-1) + p * value(lost child, d-1).
At depth 1 it is the value function. k=2 reproduces RolloutValuePolicy with
inner="best". Branch values are cached per (state, depth).
"""
import numpy as np

from gcd.unheralded import rollout as VR


class DeepPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, **kw):
        kw.setdefault("inner", "best")
        kw.setdefault("inner_top", 10)
        k = kw.pop("k", 1)
        super().__init__(table, *a, k=min(k, 2), **kw)
        self.k = k                                 # the base class only accepts 1 or 2
        self._deep = {}

    def _sync(self):
        if len(self.table) != self._size:
            self._deep = {}
        super()._sync()

    def _branch_value(self, live, clear, p, depth):
        r = (self.req0 & ~clear)[live]
        if depth <= 1 or r.size == 0:
            return self._value(r, p)
        key = (int(clear), live.tobytes(), p, depth)
        hit = self._deep.get(key)
        if hit is not None:
            return hit
        done = live & ((self.need0 & ~clear) == 0)
        best = self._value((self.req0 & ~clear)[done], p) if done.any() else None
        acts = self._inner_actions(live, clear) if (best is None or best < 1.0) else []
        if not acts and best is None:
            best = self._value(r, p)
        dead = {}
        for (q, P) in acts:
            la, ld = self._branches(live, q, P)
            c2 = clear | np.int64(1 << q)
            if q not in dead:
                dead[q] = self._branch_value(ld, c2, p, depth - 1)
            v = (1.0 - p) * self._branch_value(la, c2, p, depth - 1) + p * dead[q]
            if best is None or v > best:
                best = v
        self._deep[key] = best
        return best
