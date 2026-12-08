"""Static commitment penalty, clipped to the bracket cluster <= V* <= U.

Deferral argument: two routes that conflict only on qubits they both need
cost nothing -- measure everything else first; if both are still alive they
need exactly the same remaining qubits. Survival is wasted only when a route
must be committed to while it still has unrevealed qubits the other route does
not need, and those qubits could not be measured first because they are
contested by some other route.

For routes i, j with a conflict (a shared qubit where they need different
Paulis, or one anticommutes), let C_i be i's contested qubits (conflict with
any picked route), A = C_i minus R_j, B = C_j minus R_i. Committing to the
better of the two loses

    l_ij = (1-p)^{|R_i u R_j| - |A| - |B|}
           * min((1-(1-p)^|A|)(1-p)^|B|, (1-(1-p)^|B|)(1-p)^|A|),

weighted by the chance that no other picked route survives anyway,
prod_k (1 - (1-p)^{|R_k minus (R_i u R_j)|}). The penalty sums this over
conflicting pairs among the m coverage-picked routes, and the value is

    V = max(cluster, U_est - c * penalty).
"""
import numpy as np

from gcd.unheralded import core as U
from . import cluster


def coverage_pick_idx(R, p, m, scan=128):
    w = U.popcount(R)
    order = np.argsort(w, kind="stable")[:scan]
    cand = R[order]
    q = 1.0 - p
    gain = q ** w[order].astype(float)
    picked = []
    for _ in range(m):
        i = int(np.argmax(gain))
        if gain[i] <= 0.0:
            break
        picked.append(i)
        gain *= 1.0 - q ** U.popcount(cand[i] & ~cand).astype(float)
        gain[i] = -1.0
    return order[picked]


class StaticPolicy(cluster.ClusterPolicy):
    def __init__(self, table, *a, c=1.0, pm=12, ue="lpx", **kw):
        self.c, self.pm, self.ue = c, pm, ue
        super().__init__(table, *a, **kw)

    def penalty(self, live, clear, p):
        idx = np.flatnonzero(live)
        if idx.size < 2:
            return 0.0
        r = self.req0[idx] & ~clear
        if (U.popcount(r) == 0).any():
            return 0.0
        sel = idx[coverage_pick_idx(r, p, self.pm)]
        R = self.req0[sel] & ~clear
        pl = self.planes[:, sel] & ~clear
        sup = self.sup0[sel] & ~clear
        shared = sup[:, None] & sup[None, :]
        K = np.zeros(shared.shape, np.int64)
        for b in range(4):
            K |= (pl[b][:, None] ^ pl[b][None, :]) & shared
        np.fill_diagonal(K, 0)
        Cq = np.bitwise_or.reduce(K, axis=1)            # contested qubits per route
        q = 1.0 - p
        pen = 0.0
        s = len(sel)
        for i in range(s):
            for j in range(i + 1, s):
                if K[i, j] == 0:
                    continue
                # unknown at commitment: contested qubits, plus the anticommuting
                # ones, which the strict convention never measures
                A = int(U.popcount((Cq[i] | pl[3][i]) & ~R[j]))
                B = int(U.popcount((Cq[j] | pl[3][j]) & ~R[i]))
                if A == 0 or B == 0:
                    continue
                uni = R[i] | R[j]
                both = q ** (int(U.popcount(uni)) - A - B)
                l = both * min((1 - q ** A) * q ** B, (1 - q ** B) * q ** A)
                others = np.delete(R, [i, j])
                rescue = np.prod(1.0 - q ** U.popcount(others & ~uni).astype(float)) if others.size else 1.0
                pen += l * rescue
        return pen

    def u_est(self, live, clear, p):
        r = (self.req0 & ~clear)[live]
        return U.union_lpx(r, p) if self.ue == "lpx" else U.union_coverage(r, p)

    def static_value(self, live, clear, p):
        if not live.any():
            return 0.0
        return max(self.cluster_value(live, clear, p),
                   self.u_est(live, clear, p) - self.c * self.penalty(live, clear, p))

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.static_value(live, clear, p)
        return super()._branch_value(live, clear, p, depth)
