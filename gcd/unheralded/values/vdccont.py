"""V_dc with a continuation value: an approximation of V*, not a lower bound.

V_dc scores the fallback policy "safe qubits of S first, then the conflict DP"
and credits nothing once every route of S has died: W(empty, tau) = 0. The
optimal policy would switch to other routes there. This module replaces that
zero by an estimate of what the routes outside S are still worth,

    cont = c * eta * U_hat(O),      eta = V_dc(S) / U(S),

and also offers it as an "abandon S" option at every DP state:

    W(live, tau) = max{ stop, measurements, cont },   W(empty, tau) = cont,
    V_cont = pi(empty) * cont + sum_{T != empty} pi(T) W(T, 0).

O are the live routes outside S that the fallback policy cannot have killed
by a basis commitment: on every safe qubit of S they use, they need the same
Pauli as S and do not anticommute there, and they use no conflict qubit of S
(conservative: the DP may commit those either way). U_hat is lpx of their
requirement sets; it is not conditioned on S having failed, which overstates
it, and eta (the commitment efficiency measured on S) discounts it.
cont does not depend on the DP state, so the compiled DP and its state merging
carry over unchanged.
"""
import numpy as np
from numba import njit

from gcd.unheralded import core as U
from . import vdcfast
from . import static


@njit
def _Wc(live, touched, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, cont, memo, visited, nvis):
    if live == 0:
        return cont
    nu = 0
    for i in range(m):
        if (live >> i) & 1:
            nu |= cneed[i]
    touched &= nu
    key = (live << c) | touched
    v = memo[key]
    if v >= 0.0:
        return v
    fin = 0
    for i in range(m):
        if (live >> i) & 1 and (cneed[i] & ~touched) == 0:
            fin |= 1 << i
    best = stop[fin]
    if cont > best:
        best = cont
    if best < 1.0:
        for a in range(aj.shape[0]):
            j = aj[a]
            if (touched >> j) & 1 or (live & aneed[a]) == 0:
                continue
            t2 = touched | (1 << j)
            v2 = q1 * _Wc(live & ~akill[a], t2, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, cont, memo, visited, nvis) \
                + p * _Wc(live & ~atouch[a], t2, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, cont, memo, visited, nvis)
            if v2 > best:
                best = v2
    memo[key] = best
    visited[nvis[0]] = key
    nvis[0] += 1
    return best


@njit
def _core(m, c, cneed, aj, aneed, atouch, akill, anti, g, q1, p, cont, memo, visited, nvis):
    stop = vdcfast._stop_table(anti, m, q1)
    tot = g[0] * cont
    for T in range(1, 1 << m):
        if g[T] > 1e-15:
            tot += g[T] * _Wc(T, 0, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, cont, memo, visited, nvis)
    n = nvis[0]
    for k in range(n):
        memo[visited[k]] = -1.0
    nvis[0] = 0
    return tot


class ContDcPolicy(vdcfast.FastDcPolicy):
    """`vdc_cont` returns (V_dc, U(S), Uhat(O)); `cont_value` combines them for a given c."""

    def vdc_parts(self, live, clear, p, cs=(1.0,)):
        """(V_dc, U(S), [V_cont for each c in cs])."""
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return 0.0, 0.0, [0.0] * len(cs)
        r = self.req0[idx] & ~clear
        if (U.popcount(r) == 0).any():
            return 1.0, 1.0, [1.0] * len(cs)
        sel_all = idx[static.coverage_pick_idx(r, p, self.dm, self.dscan)]
        q1 = 1.0 - p
        nc = ~int(clear)
        need_all = [[int(self.need_b[b][i]) & nc for b in range(3)] for i in sel_all]
        anti_all = [int(self.anti_b[i]) & nc for i in sel_all]
        allneed, anyanti = [0, 0, 0], 0
        m, conflict, needany = 0, 0, 0
        for k in range(len(sel_all)):
            an = [allneed[b] | need_all[k][b] for b in range(3)]
            aa = anyanti | anti_all[k]
            nany = an[0] | an[1] | an[2]
            conf = (an[0] & an[1]) | (an[0] & an[2]) | (an[1] & an[2]) | (aa & nany)
            if k > 0 and bin(conf).count("1") > self.cmax:
                break
            allneed, anyanti, m, conflict, needany = an, aa, k + 1, conf, nany
        sel = sel_all[:m]
        need, anti = need_all[:m], anti_all[:m]
        req = [int(self.req0[i]) & nc for i in sel]
        us = U.union_exact(np.array(req, dtype=np.int64), p, m=m)
        safe = needany & ~conflict
        cq = [j for j in range(self.table.n) if (conflict >> j) & 1]
        c = len(cq)
        if c > self.cmax:                                  # rare: no continuation
            v = vdcfast.FastDcPolicy.vdc(self, live, clear, p)
            return v, us, [v] * len(cs)
        loc = {q: j for j, q in enumerate(cq)}

        def to_loc(x):
            out = 0
            x &= conflict
            while x:
                lo = x & -x
                out |= 1 << loc[lo.bit_length() - 1]
                x ^= lo
            return out

        cneed = np.zeros(m, np.int64)
        cb = np.zeros((m, 3), np.int64)
        csup = np.zeros(m, np.int64)
        anti_full = np.array(anti, dtype=np.int64)
        for i in range(m):
            for b in range(3):
                cb[i, b] = to_loc(need[i][b])
            cneed[i] = cb[i, 0] | cb[i, 1] | cb[i, 2]
            csup[i] = cneed[i] | to_loc(anti[i])
        aj, aneed, atouch, akill = [], [], [], []
        for j in range(c):
            touch = 0
            for i in range(m):
                if (csup[i] >> j) & 1:
                    touch |= 1 << i
            for b in range(3):
                nd = 0
                for i in range(m):
                    if (cb[i, b] >> j) & 1:
                        nd |= 1 << i
                if nd:
                    aj.append(j); aneed.append(nd); atouch.append(touch); akill.append(touch & ~nd)
        ssafe = np.array([req[i] & safe for i in range(m)], dtype=np.int64)
        N = 1 << m
        un = np.zeros(N, dtype=np.int64)
        for i in range(m):
            un[1 << i: 1 << (i + 1)] = un[:1 << i] | ssafe[i]
        g = q1 ** U.popcount(un).astype(float)
        masks = np.arange(N)
        for i in range(m):
            sel_i = (masks >> i) & 1 == 0
            g[sel_i] -= g[masks[sel_i] | (1 << i)]

        # outside routes the fallback policy cannot have killed by a commitment
        out = np.setdiff1d(idx, sel)
        uhat = 0.0
        if out.size:
            nb = [(self.need_b[b][out] & nc) for b in range(3)]
            an_o = self.anti_b[out] & nc
            bad = (an_o & safe) != 0
            for b in range(3):
                bad |= (nb[b] & safe & ~allneed[b]) != 0      # needs another Pauli on a safe qubit
            sup_o = nb[0] | nb[1] | nb[2] | an_o
            bad |= (sup_o & conflict) != 0                    # uses a conflict qubit of S
            keep = out[~bad]
            if keep.size:
                uhat = U.union_lpx(self.req0[keep] & ~clear, p)

        def run(cont):
            size = 1 << (m + c)
            if self._memo.size < size:
                self._memo = np.full(size, -1.0)
                self._visited = np.empty(size, np.int64)
            return _core(m, c, cneed, np.array(aj, np.int64), np.array(aneed, np.int64),
                         np.array(atouch, np.int64), np.array(akill, np.int64),
                         anti_full, g, q1, p, cont, self._memo, self._visited, self._nvis)

        v0 = min(max(run(0.0), 0.0), 1.0)
        eta = min(1.0, v0 / us) if us > 0 else 0.0
        vals = []
        for cc in cs:
            cont = min(1.0, cc * eta * uhat)
            vals.append(v0 if cont <= 0.0 else min(max(run(cont), 0.0), 1.0))
        return v0, us, vals
