"""Deferred-conflict value V_dc <= V*: safe qubits first, conflicts resolved optimally.

For m picked routes, classify the untouched qubits they use:
  safe      some route needs a measurement there and all routes touching it
            need the same Pauli (none anticommutes there)
  conflict  routes touching it need different Paulis, or one anticommutes
            while another needs a measurement
  anti-only every route touching it anticommutes there: never measured.

Policy: measure every safe qubit first (it commits nothing, it only reveals
losses), then play the conflict qubits optimally given which routes are still
alive, and stop when the best is to stop; success iff some finished route has
its never-measured (anticommuting) qubits alive. Its success probability is

    V_dc = sum_T Pr[exactly the routes T survive the safe phase] * W(T),

Pr from the safe-phase unions by Moebius inversion over the 2^m subsets, W(T)
by an exact DP over the conflict qubits (state: live routes, touched conflict
qubits), memoised within the call and shared across all T. It is the exact
success probability of an explicit policy on m routes, so V_dc <= V*. With no
conflict qubits it is the exact union of the m routes.
"""
import numpy as np

from gcd.unheralded import core as U
from gcd.unheralded import rollout as VR
from . import static


def _popc(x):
    return bin(x).count("1")


class DcPolicy(VR.RolloutValuePolicy):
    def __init__(self, table, *a, dm=8, dscan=128, cmax=12, how="dc", c=1.0, **kw):
        self.dm, self.dscan, self.cmax, self.how, self.c = dm, dscan, cmax, how, c
        self.stats = {"calls": 0, "states": 0, "conflict_qubits": 0}
        super().__init__(table, *a, value="lpx", **kw)

    def _build(self):
        super()._build()
        t = self.table
        bit = (1 << np.arange(t.n, dtype=np.int64))
        keep = np.ones(t.n, bool)
        if t.target is not None:
            keep[t.target] = False
        self.need_b = [((t.supp & ~t.anti & (t.basis == b) & keep).astype(np.int64) * bit).sum(axis=1)
                       for b in (1, 2, 3)]
        self.anti_b = ((t.anti & keep).astype(np.int64) * bit).sum(axis=1)

    def _value(self, r, p):                       # stop value: finished routes need no commitments
        return U.union_lpx(r, p) if r.size else 0.0

    def vdc(self, live, clear, p, return_parts=False):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return (0.0, 0.0) if return_parts else 0.0
        r = self.req0[idx] & ~clear
        if (U.popcount(r) == 0).any():
            return (1.0, 1.0) if return_parts else 1.0
        sel_all = idx[static.coverage_pick_idx(r, p, self.dm, self.dscan)]
        q1 = 1.0 - p
        # longest prefix of the coverage order whose conflict qubits stay <= cmax
        for m in range(len(sel_all), 0, -1):
            sel = sel_all[:m]
            need = [[int(self.need_b[b][i] & ~clear) for b in range(3)] for i in sel]
            anti = [int(self.anti_b[i] & ~clear) for i in sel]
            req = [int(self.req0[i] & ~clear) for i in sel]
            allneed = [0, 0, 0]
            for nd in need:
                for b in range(3):
                    allneed[b] |= nd[b]
            anyanti = 0
            for a in anti:
                anyanti |= a
            needany = allneed[0] | allneed[1] | allneed[2]
            multi = (allneed[0] & allneed[1]) | (allneed[0] & allneed[2]) | (allneed[1] & allneed[2])
            conflict = multi | (anyanti & needany)
            if _popc(conflict) <= self.cmax or m == 1:
                break
        safe = needany & ~conflict
        cq = [j for j in range(self.table.n) if (conflict >> j) & 1]
        c = len(cq)
        loc = {q: j for j, q in enumerate(cq)}
        # per route, local conflict structure
        cneed, cbasis, csup = [], [], []
        for i in range(m):
            nb, bas = 0, {}
            for b in range(3):
                x = need[i][b] & conflict
                while x:
                    lo = x & -x
                    j = loc[lo.bit_length() - 1]
                    nb |= 1 << j
                    bas[j] = b + 1
                    x ^= lo
            sa = 0
            x = anti[i] & conflict
            while x:
                lo = x & -x
                sa |= 1 << loc[lo.bit_length() - 1]
                x ^= lo
            cneed.append(nb); cbasis.append(bas); csup.append(nb | sa)
        # action kill masks: alive branch of measuring P on local qubit j kills routes
        # touching j that anticommute there or need another Pauli; lost branch kills all touching j
        actions = []
        for j in range(c):
            touch = 0
            for i in range(m):
                if (csup[i] >> j) & 1:
                    touch |= 1 << i
            for P in sorted({cbasis[i][j] for i in range(m) if j in cbasis[i]}):
                kill = 0
                for i in range(m):
                    if (csup[i] >> j) & 1 and cbasis[i].get(j) != P:
                        kill |= 1 << i
                actions.append((j, touch, kill))
        stopc, memo = {}, {}

        def stop_value(fin):
            if fin == 0:
                return 0.0
            v = stopc.get(fin)
            if v is None:
                sets = [anti[i] for i in range(m) if (fin >> i) & 1]
                if any(s == 0 for s in sets):
                    v = 1.0
                else:
                    v = U.union_exact(np.array(sets, dtype=np.int64), p, m=len(sets))
                stopc[fin] = v
            return v

        def W(live_m, touched):
            if live_m == 0:
                return 0.0
            key = (live_m, touched)
            v = memo.get(key)
            if v is not None:
                return v
            fin = 0
            for i in range(m):
                if (live_m >> i) & 1 and (cneed[i] & ~touched) == 0:
                    fin |= 1 << i
            best = stop_value(fin)
            if best < 1.0:
                for (j, touch, kill) in actions:
                    if (touched >> j) & 1 or not (live_m & touch):
                        continue
                    t2 = touched | (1 << j)
                    v2 = q1 * W(live_m & ~kill, t2) + p * W(live_m & ~touch, t2)
                    if v2 > best:
                        best = v2
            memo[key] = best
            return best

        # safe phase: f(S) = Pr[all routes in S alive on their safe qubits], then Moebius
        ssafe = np.array([req[i] & safe for i in range(m)], dtype=np.int64)
        N = 1 << m
        un = np.zeros(N, dtype=np.int64)
        for i in range(m):
            un[1 << i: 1 << (i + 1)] = un[:1 << i] | ssafe[i]
        f = q1 ** U.popcount(un).astype(float)
        g = f.copy()
        masks = np.arange(N)
        for i in range(m):
            sel_i = (masks >> i) & 1 == 0
            g[sel_i] -= g[masks[sel_i] | (1 << i)]
        tot = 0.0
        for T in range(1, N):
            if g[T] > 1e-15:
                tot += g[T] * W(T, 0)
        self.stats["calls"] += 1
        self.stats["states"] += len(memo)
        self.stats["conflict_qubits"] += c
        tot = min(max(tot, 0.0), 1.0)
        if return_parts:
            return tot, U.union_exact(np.array(req, dtype=np.int64), p, m=m)
        return tot

    def value_of(self, live, clear, p):
        if self.how == "dc":
            return self.vdc(live, clear, p)
        # efficiency-weighted lpx with V_dc as the numerator
        r = (self.req0 & ~clear)[live]
        if r.size == 0:
            return 0.0
        v, us = self.vdc(live, clear, p, return_parts=True)
        if self.how == "shrink":
            # V_dc(S) + c * eta * (lpx - U(S)), eta = V_dc(S)/U(S): c = 0 is V_dc,
            # c = 1 is lpx * V_dc/U (up to rounding)
            return v + self.c * (v / us if us > 0 else 0.0) * (U.union_lpx(r, p) - us)
        return U.union_lpx(r, p) * (min(1.0, v / us) if us > 0 else 0.0)

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.value_of(live, clear, p)
        return super()._branch_value(live, clear, p, depth)
