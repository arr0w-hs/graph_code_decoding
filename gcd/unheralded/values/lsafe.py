"""Safe fallback bound L <= V*: cov with only safely detectable losses credited.

Priority list S_1..S_m. The fallback policy follows the highest-priority route
not known dead, measuring its *safe* qubits first (no conflict with any other
listed route, not anticommuting), then the rest. If S_k survives and every
earlier S_j has a loss in

    D_jk = S_j minus (S_k u K_j u A_j)

(K_j: S_j's conflict qubits with other listed routes, A_j: its anticommuting
qubits, never measured under the strict convention), each earlier route is
found dead before anything harmful to S_k is committed, and the policy
succeeds via S_k. These events are disjoint in k and Harris bounds each, so

    V* >= L = sum_k (1-p)^|S_k| prod_{j<k} (1 - (1-p)^|D_jk|).

cov is the same sum with D_jk replaced by S_j minus S_k. Conflicts of S_j with
S_k itself lie in S_k and drop out, so only conflicts with *other* listed
routes, and the anticommuting qubits, shrink the safe sets.

The list is built greedily on L's own provisional gains from each of `seeds`
lightest routes; the final L is recomputed with K_j over the whole list (a
larger K_j only shrinks safe sets, so the bound stays valid), and the best
seed is taken.
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR


class LSafePolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, seeds=4, lm=16, lscan=128, **kw):
        self.seeds, self.lm, self.lscan = seeds, lm, lscan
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

    @staticmethod
    def _final(order, R, A, Kmat, q):
        """L on a fixed priority list, K_j over the whole list."""
        idx = np.array(order)
        K = np.bitwise_or.reduce(Kmat[np.ix_(idx, idx)], axis=1)
        safe = R[idx] & ~K & ~A[idx]
        tot = 0.0
        for k in range(len(idx)):
            f = q ** float(U.popcount(R[idx[k]]))
            for j in range(k):
                f *= 1.0 - q ** float(U.popcount(safe[j] & ~R[idx[k]]))
            tot += f
        return min(tot, 1.0)

    def lsafe(self, live, clear, p):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return 0.0
        r = self.req0[idx] & ~clear
        w = U.popcount(r)
        if (w == 0).any():
            return 1.0
        order = np.argsort(w, kind="stable")[:self.lscan]
        idx, R, w = idx[order], r[order], w[order]
        pl = self.planes[:, idx] & ~clear
        A = pl[3]
        sup = self.sup0[idx] & ~clear
        shared = sup[:, None] & sup[None, :]
        Kmat = np.zeros(shared.shape, np.int64)
        for b in range(4):
            Kmat |= (pl[b][:, None] ^ pl[b][None, :]) & shared
        np.fill_diagonal(Kmat, 0)
        q = 1.0 - p
        base = q ** w.astype(float)
        best, seen = 0.0, set()
        for s0 in range(len(R)):
            if len(seen) >= self.seeds:
                break
            if int(R[s0]) in seen:
                continue
            seen.add(int(R[s0]))
            picked = [s0]
            while len(picked) < self.lm:
                pk = np.array(picked)
                Kp = np.bitwise_or.reduce(Kmat[np.ix_(pk, pk)], axis=1)
                safe = R[pk] & ~Kp & ~A[pk]
                gain = base.copy()
                for sj in safe:
                    gain *= 1.0 - q ** U.popcount(sj & ~R).astype(float)
                gain[pk] = -1.0
                i = int(np.argmax(gain))
                if gain[i] <= 0.0:
                    break
                picked.append(i)
            best = max(best, self._final(picked, R, A, Kmat, q))
        return best

    def _value(self, r, p):
        return U.union_coverage(r, p)                     # stop value, as cov

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.lsafe(live, clear, p)
        return super()._branch_value(live, clear, p, depth)


from . import cluster as _cluster


class LMaxPolicy(LSafePolicy):
    """max(L, cluster): both certified lower bounds on V*, so is the maximum."""
    cm, cscan = 12, 128
    cluster_value = _cluster.ClusterPolicy.cluster_value

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return max(self.lsafe(live, clear, p), self.cluster_value(live, clear, p))
        return super()._branch_value(live, clear, p, depth)
