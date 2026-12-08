"""Value = U minus a commitment charge estimated by simulating a cheap base policy.

By the telescoped commitment identity, for any policy pi

    V^pi(s) = U(s) - E[ sum_t (1-p) Delta_t + U(s_T) - U(done_T) ].

Per loss pattern L the bracket is 1[some route avoids L] - 1[pi succeeds on L]
(pi only succeeds if a route survives), so the charge is the probability that
some route survives the losses but the base policy still fails -- the
survival it wastes on basis commitments and on stopping. The value

    V(s) = U_M(s) - (1/N) sum_{j<N} ( 1[route avoids L_j] - 1[base succeeds on L_j] )

takes U from M cheap bitmask samples and the charge from N base-policy runs on
the first N of the same samples (common random numbers throughout). With
M = N it is exactly the Monte Carlo success of the base policy (Bertsekas
rollout); M > N spends the cheap samples on the large term and the expensive
simulations on the small one.

Base policy: at each step follow the live route with the fewest measurements
left (ties: shorter requirement set, then lower index), measure its lowest
remaining qubit in its basis, reroute after a loss, stop at the first finished
route; success iff some finished route has its whole requirement set alive.
All N runs advance in lockstep on bitmasks.
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR


class SimPenaltyPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, M=4000, N=64, seed=777, base="shortest", **kw):
        self.M, self.N, self.seed, self.base = M, N, seed, base
        self.simulations = 0
        super().__init__(table, *a, value="cov", **kw)

    def _build(self):
        super()._build()
        t = self.table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        self.bit = bit
        self.supp0 = (t.supp.astype(np.int64) * bit).sum(axis=1)
        self._L, self._p_last = None, None

    def _samples(self, p):
        if self._L is None or self._p_last != p:
            rng = np.random.default_rng(self.seed)
            n = self.table.n
            self._L = ((rng.random((self.M, n)) < p).astype(np.int64) * self.bit).sum(axis=1)
            self._p_last = p
        return self._L

    # -- pieces ----------------------------------------------------------
    @staticmethod
    def _survive(r, L):
        """Per sample: does some set in r avoid L?"""
        alive = np.zeros(len(L), bool)
        if r.size == 0:
            return alive
        m = U._minimal_sets(r)
        if (m == 0).any():
            alive[:] = True
            return alive
        for chunk in np.array_split(m, max(1, len(m) // 64)):
            alive |= ((L[:, None] & chunk[None, :]) == 0).any(axis=1)
        return alive

    def _value(self, r, p):
        """Stop value: survival of the finished routes (the base policy stops)."""
        return float(self._survive(r, self._samples(p)).mean())

    CELLS = 200_000      # samples x routes per lockstep chunk: ~10 MB of temporaries

    def _base_success(self, live, clear, L):
        """Lockstep runs of the base policy from (live, clear) on the samples L,
        in chunks of samples so that memory stays bounded whatever N and the
        pool size are."""
        rows = np.flatnonzero(live)
        succ = np.zeros(len(L), bool)
        if rows.size == 0:
            return succ
        if self.base == "vote":
            t = self.table
            needM = ((self.need0[rows][:, None] >> np.arange(t.n)) & 1).astype(bool)
            supM = t.supp[rows].copy()
            if t.target is not None:
                supM[:, t.target] = False
            self._vm = ([(needM & (t.basis[rows] == P)).astype(float) for P in (1, 2, 3)],
                        supM.astype(float))
        step = max(1, self.CELLS // rows.size)
        for s in range(0, len(L), step):
            succ[s:s + step] = self._base_chunk(rows, clear, L[s:s + step])
        return succ

    def _base_chunk(self, rows, clear, L):
        t = self.table
        N = len(L)
        succ = np.zeros(N, bool)
        R, Nd, Sp = self.req0[rows], self.need0[rows], self.supp0[rows]
        basis, anti = t.basis[rows], t.anti[rows]
        Lv = np.ones((N, rows.size), bool)
        C = np.full(N, clear, dtype=np.int64)
        active = np.ones(N, bool)
        big = np.int64(1 << 40)
        for _ in range(t.n + 1):
            if not active.any():
                break
            rem = Nd[None, :] & ~C[:, None]
            done = Lv & (rem == 0)
            hd = active & done.any(axis=1)
            if hd.any():
                ok = done[hd] & ((R[None, :] & ~C[hd, None] & L[hd, None]) == 0)
                succ[hd] = ok.any(axis=1)
                active &= ~hd
            active &= Lv.any(axis=1)
            if not active.any():
                break
            a = np.flatnonzero(active)
            if self.base == "vote":
                q, P = self._vote(rows, Lv[a], C[a], R, rem[a])
                low = np.left_shift(np.int64(1), q)
            else:
                key = U.popcount(rem[a]) * 64 + U.popcount(R[None, :] & ~C[a, None])
                key = np.where(Lv[a], key, big)
                i = np.argmin(key, axis=1)
                nd = rem[a, i]
                low = nd & -nd
                q = np.log2(low.astype(np.float64)).astype(np.int64)
                P = basis[i, q]
            lost = ((L[a] >> q) & 1).astype(bool)
            cols_supp = ((Sp[None, :] >> q[:, None]) & 1).astype(bool)
            bq = basis[:, q].T                     # (len(a), m)
            aq = anti[:, q].T
            keep = ~aq & ((bq == 0) | (bq == P[:, None]))
            Lv[a] &= np.where(lost[:, None], ~cols_supp, keep)
            C[a] |= low
        return succ

    def _vote(self, rows, Lv, C, R, rem):
        """Per sample: the (q, P) that discards the least survival weight
        sum (1-p)^|R_i| among live routes, among those some live route still
        needs; ties to the one advancing the most weight."""
        n = self.table.n
        BP, supM = self._vm
        W = np.where(Lv, (1.0 - self._pcur) ** U.popcount(R[None, :] & ~C[:, None]), 0.0)
        Ssup = W @ supM
        free = ((C[:, None] >> np.arange(n)) & 1) == 0
        best = np.full(len(C), -np.inf)
        bq = np.zeros(len(C), np.int64)
        bP = np.zeros(len(C), np.int64)
        for k, B in enumerate(BP):
            SP = W @ B
            ok = free & ((Lv.astype(float) @ B) > 0)
            sc = np.where(ok, -(Ssup - SP) + 1e-6 * SP, -np.inf)
            j = np.argmax(sc, axis=1)
            v = sc[np.arange(len(C)), j]
            upd = v > best
            best[upd], bq[upd], bP[upd] = v[upd], j[upd], k + 1
        return bq, bP

    def sim_value(self, live, clear, p):
        self._pcur = p
        L = self._samples(p)
        r = (self.req0 & ~clear)[live]
        surv = self._survive(r, L)
        n = self.N
        base = self._base_success(live, clear, L[:n])
        self.simulations += n
        charge = float((surv[:n] & ~base).mean())
        return float(surv.mean()) - charge

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.sim_value(live, clear, p)
        return super()._branch_value(live, clear, p, depth)
