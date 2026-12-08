"""V_dc with the conflict DP compiled (numba); same value as vdc.DcPolicy.

Exact speed-ups over vdc.py:
  - memo key drops touched qubits no live route still needs (they cannot
    matter any more), so equivalent states are merged;
  - only measurements (j, P) with some live route needing P at j are tried:
    any other measurement only kills routes, and W is monotone in the live set;
  - stop values for all 2^m finished sets come from one zeta transform of the
    inclusion-exclusion terms instead of one union_exact call per set;
  - the DP runs in numba on a dense memo (2^m x 2^c, grown on demand) that is
    reused across calls and reset only where it was written. Not cached on disk: numba
    segfaults when loading cached recursive functions.
"""
import numpy as np
from numba import njit

from gcd.unheralded import core as U
from . import vdc as V
from . import static


@njit
def _stop_table(anti, m, q1):
    """stop[fin] = Pr[some route in fin has all its anti qubits alive], by zeta transform."""
    N = 1 << m
    st = np.zeros(N)
    un = np.zeros(N, np.int64)
    for S in range(1, N):
        lo = S & -S
        i = 0
        while (lo >> i) != 1:
            i += 1
        un[S] = un[S ^ lo] | anti[i]
        k, x, c = 0, S, 0
        while x:
            x &= x - 1
            k += 1
        y = un[S]
        while y:
            y &= y - 1
            c += 1
        st[S] = (1.0 if k % 2 == 1 else -1.0) * q1 ** c
    for i in range(m):
        b = 1 << i
        for S in range(N):
            if S & b:
                st[S] += st[S ^ b]
    return st


@njit
def _W(live, touched, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, memo, visited, nvis):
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
    if best < 1.0:
        for a in range(aj.shape[0]):
            j = aj[a]
            if (touched >> j) & 1 or (live & aneed[a]) == 0:
                continue
            t2 = touched | (1 << j)
            v2 = q1 * _W(live & ~akill[a], t2, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, memo, visited, nvis) \
                + p * _W(live & ~atouch[a], t2, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, memo, visited, nvis)
            if v2 > best:
                best = v2
    memo[key] = best
    visited[nvis[0]] = key
    nvis[0] += 1
    return best


@njit
def _vdc_core(m, c, cneed, aj, aneed, atouch, akill, anti, g, q1, p, memo, visited, nvis):
    stop = _stop_table(anti, m, q1)
    tot = 0.0
    for T in range(1, 1 << m):
        if g[T] > 1e-15:
            tot += g[T] * _W(T, 0, m, c, cneed, aj, aneed, atouch, akill, stop, q1, p, memo, visited, nvis)
    n = nvis[0]
    for k in range(n):                             # reset only what was written
        memo[visited[k]] = -1.0
    nvis[0] = 0
    return tot, n


class FastDcPolicy(V.DcPolicy):
    def __init__(self, table, *a, cache_size=200000, **kw):
        self.cache_size = cache_size
        self._cache = {}
        super().__init__(table, *a, **kw)

    def _build(self):
        super()._build()
        self._memo = np.full(1, -1.0)                 # grown on demand to 2^(m+c)
        self._visited = np.empty(1, np.int64)
        self._nvis = np.zeros(1, np.int64)

    def vdc(self, live, clear, p, return_parts=False, sel=None):
        """V_dc of the live routes; `sel` (route indices, in priority order) replaces the coverage pick."""
        self.last_m, self.last_sel = 0, np.zeros(0, np.int64)
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return (0.0, 0.0) if return_parts else 0.0
        r = self.req0[idx] & ~clear
        if (U.popcount(r) == 0).any():
            return (1.0, 1.0) if return_parts else 1.0
        if sel is None:
            sel_all = idx[static.coverage_pick_idx(r, p, self.dm, self.dscan)]
        else:
            sel_all = np.array([i for i in sel if live[i]], dtype=np.int64)
            if sel_all.size == 0:
                return (0.0, 0.0) if return_parts else 0.0
        q1 = 1.0 - p
        nc = ~int(clear)
        need_all = [[int(self.need_b[b][i]) & nc for b in range(3)] for i in sel_all]
        anti_all = [int(self.anti_b[i]) & nc for i in sel_all]
        # longest prefix of the coverage order whose conflict qubits stay <= cmax:
        # conflict(m) only grows with m, so scan prefixes upwards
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
        self.last_m, self.last_sel = m, sel_all[:m]    # routes scored, for diagnostics
        need, anti = need_all[:m], anti_all[:m]
        req = [int(self.req0[i]) & nc for i in sel_all[:m]]
        safe = needany & ~conflict
        cq = [j for j in range(self.table.n) if (conflict >> j) & 1]
        c = len(cq)
        if c > self.cmax:                              # a single route over the cap: rare, keep the old path
            return super().vdc(live, clear, p, return_parts)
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
        csup = np.zeros(m, np.int64)
        cb = np.zeros((m, 3), np.int64)                # local need mask per Pauli
        anti_full = np.array(anti, dtype=np.int64)    # stop values use the full anti sets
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
        # safe phase: Moebius over the 2^m subsets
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
        key = (p, m, cneed.tobytes(), anti_full.tobytes(), g.tobytes(), bytes(np.array(aj + aneed + atouch, np.int64)))
        hit = self._cache.get(key) if self.cache_size else None
        if hit is not None:
            self.stats["hits"] = self.stats.get("hits", 0) + 1
            tot = hit
        else:
            tot = self._core(m, c, cneed, aj, aneed, atouch, akill, anti_full, g, q1, p)
            if self.cache_size:
                if len(self._cache) >= self.cache_size:
                    self._cache.clear()
                self._cache[key] = tot
        tot = min(max(tot, 0.0), 1.0)
        if return_parts:
            return tot, U.union_exact(np.array(req, dtype=np.int64), p, m=m)
        return tot

    def _core(self, m, c, cneed, aj, aneed, atouch, akill, anti_full, g, q1, p):
        size = 1 << (m + c)
        if self._memo.size < size:
            self._memo = np.full(size, -1.0)
            self._visited = np.empty(size, np.int64)
        tot, nstates = _vdc_core(m, c, cneed, np.array(aj, np.int64), np.array(aneed, np.int64),
                                 np.array(atouch, np.int64), np.array(akill, np.int64),
                                 anti_full, g, q1, p, self._memo, self._visited, self._nvis)
        self.stats["calls"] += 1
        self.stats["states"] += nstates
        self.stats["conflict_qubits"] += c
        return tot
