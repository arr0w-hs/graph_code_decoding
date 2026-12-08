"""Chain-decomposed route family V_chain <= V*: local modifications of one route, solved block by block.

Base route r0 = (X0, Z0). A modification m = (mx, mz) multiplies the two
halves by stabilisers; its region D_m is where it changes a Pauli, and it must
avoid r0's anticommuting qubits. Modifications are grouped into slots 1..k by
their distance from those qubits; slot j picks one of its choices (or none),
and its window W_j is the union of its regions. Only consecutive windows may
overlap, so every qubit lies in at most two windows, and its Paulis depend on
the choices of those slots only. Any choice sequence whose combined halves
commute on every window qubit is again a g-SPF pair with r0's anticommuting
set: the family has a chain structure.

Block j holds the window qubits whose last window is W_j; their Paulis are
fixed by (m_{j-1}, m_j). The policy plays block 1, completes some choice m_1,
then block 2 among the choices compatible with m_1, and so on; the frame
(r0's measured qubits outside every window) is independent of the choices. Its
success probability is

    V_chain = (1-p)^{|frame| + |anti minus target|} * W_1,
    W_j(a) = optimum on block j over the choices b compatible with a, where
             completing b pays W_{j+1}(b), W_{k+1} = 1,

each W_j an exact DP over the block's measurements. It is the success
probability of an explicit policy, so V_chain <= V*, from any state: measured
and dead qubits only restrict the configurations each block starts from. With
disjoint windows it is the product of independent patch optima (V_A).
"""
from collections import deque
from functools import lru_cache

import numpy as np

_BANDS = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2))
BUDGET = 200000                                    # DP states per block before giving up


class TooBig(Exception):
    """A block DP exceeded BUDGET states; the caller drops that family."""


@lru_cache(maxsize=100000)
def block_value(used, basis, reward, live0, malive0, p):
    """Exact optimum on one block. Config c needs the qubits in used[c] measured alive in
    basis[c]; once complete it can be cashed for reward[c]."""
    nc = len(used)
    nq = max((u.bit_length() for u in used), default=0)
    users, byP = [0] * nq, [dict() for _ in range(nq)]
    for c in range(nc):
        for q in range(nq):
            if used[c] >> q & 1:
                users[q] |= 1 << c
                byP[q][basis[c][q]] = byP[q].get(basis[c][q], 0) | 1 << c

    # compat[c]: configs whose Paulis agree with c's on every shared qubit
    compat = [sum(1 << d for d in range(nc)
                  if all(basis[c][q] == basis[d][q] for q in range(nq) if used[c] >> q & used[d] >> q & 1))
              for c in range(nc)]
    memo, nstates = {}, [0]

    def V(live, malive):
        hit = memo.get((live, malive))                 # raw state first: most calls are hits
        if hit is not None:
            return hit
        raw = (live, malive)
        # canonical state: a live config c is dominated by a compatible live d that pays at
        # least as much and needs nothing c does not (ties: keep the lower index); measured
        # qubits no live config uses are irrelevant
        for c in range(nc):
            if live >> c & 1:
                rest = compat[c] & live & ~(1 << c)
                while rest:
                    d = (rest & -rest).bit_length() - 1
                    rest &= rest - 1
                    nd, nc_ = used[d] & ~malive, used[c] & ~malive
                    if nd & ~nc_ == 0 and reward[d] >= reward[c] and \
                            (reward[d] > reward[c] or nd != nc_ or d < c):
                        live &= ~(1 << c)
                        break
        u = 0
        for c in range(nc):
            if live >> c & 1:
                u |= used[c]
        malive &= u
        key = (live, malive)
        hit = memo.get(key)
        if hit is None:
            if nstates[0] >= BUDGET:
                raise TooBig
            nstates[0] += 1
            hit = _V(live, malive)
            memo[key] = hit
        memo[raw] = hit
        return hit

    def _V(live, malive):
        best = top = 0.0
        need = 0
        for c in range(nc):
            if live >> c & 1:
                top = max(top, reward[c])
                if used[c] & ~malive == 0:
                    best = max(best, reward[c])
                else:
                    need |= used[c]
        need &= ~malive
        if need == 0 or best >= top - 1e-15:
            return best
        # a consensus qubit (every live config using it wants the same Pauli) is measured at
        # once: that kills no alternative and measurements are free, so it is optimal
        conflict = 0
        for q in range(nq):
            if need >> q & 1:
                k = 0
                for withP in byP[q].values():
                    if withP & live:
                        k += 1
                if k == 1:
                    return (1 - p) * V(live, malive | 1 << q) + p * V(live & ~users[q], malive)
                conflict |= 1 << q
        need = conflict
        for q in range(nq):
            if need >> q & 1:
                dead = V(live & ~users[q], malive)
                for withP in byP[q].values():
                    if withP & live:
                        v = (1 - p) * V(live & ~(users[q] & ~withP), malive | 1 << q) + p * dead
                        if v > best:
                            best = v
        return best

    return V(live0, malive0)


class ChainFamily:
    """A chain-structured family around one base route; `value` from any state."""

    def __init__(self, tab, i, mods, slots, target):
        n = tab.n
        self.n, self.base = n, i
        x0, z0 = tab.xs[i], tab.zs[i]
        anti0 = tab.anti[i]
        used0 = tab.supp[i] & ~anti0
        if target is not None:
            used0 = used0.copy()
            used0[target] = False
        win = [np.zeros(n, bool) for _ in slots]
        for j, s in enumerate(slots):
            for k in s:
                win[j] |= mods[k][2]
        last = np.full(n, -1)
        for j, w in enumerate(win):
            last[w] = j
        self.frame = np.flatnonzero(used0 & (last < 0))
        self.frame_basis = tab.basis[i, self.frame]
        self.nanti = int(anti0.sum()) - (1 if target is not None and anti0[target] else 0)
        self.anti = np.flatnonzero(anti0 & (np.arange(n) != (target if target is not None else -1)))
        zero = np.zeros(2 * n, np.uint8)
        choices = [[(zero, zero)] + [(mods[k][0], mods[k][1]) for k in s] for s in slots]
        self.blocks = []
        for j in range(len(slots)):
            qs = np.flatnonzero(last == j)
            prev = choices[j - 1] if j > 0 else [(zero, zero)]
            table = []
            for (ax, az) in prev:
                row = []
                for (bx, bz) in choices[j]:
                    X, Z = x0 ^ ax ^ bx, z0 ^ az ^ bz
                    xq, xz = X[qs], X[n + qs]
                    zq, zz = Z[qs], Z[n + qs]
                    if ((xq & zz) ^ (xz & zq)).any():
                        row.append(None)                # anticommutes on the window: invalid
                        continue
                    px, pz = xq + 2 * xz, zq + 2 * zz
                    b = np.maximum(px, pz)
                    row.append((sum(1 << t for t in range(len(qs)) if b[t]), tuple(int(v) for v in b)))
                table.append(row)
            self.blocks.append((qs, table))
        self.size = [len(c) for c in choices]

    def value(self, meas, dead, p):
        """meas: {qubit: basis} measured alive; dead: int bitmask of qubits found lost."""
        f = (1 - p) ** self.nanti
        for q in self.anti:
            if int(q) in meas or dead >> int(q) & 1:
                return 0.0
        for q, P in zip(self.frame, self.frame_basis):
            q = int(q)
            if dead >> q & 1 or (q in meas and meas[q] != P):
                return 0.0
            if q not in meas:
                f *= 1 - p
        Wn = None
        for j in range(len(self.blocks) - 1, -1, -1):
            qs, table = self.blocks[j]
            dl = sum(1 << t for t, q in enumerate(qs) if dead >> int(q) & 1)
            ml = [(t, meas[int(q)]) for t, q in enumerate(qs) if int(q) in meas]
            malive = sum(1 << t for t, _ in ml)
            W = []
            for row in table:
                cfg = {}
                for b, c in enumerate(row):
                    if c is None:
                        continue
                    u, bas = c
                    if u & dl or any(u >> t & 1 and bas[t] != P for t, P in ml):
                        continue
                    r = 1.0 if Wn is None else Wn[b]
                    if r > cfg.get(c, -1.0):
                        cfg[c] = r
                if not cfg:
                    W.append(0.0)
                    continue
                keys = sorted(cfg)
                W.append(block_value(tuple(k[0] for k in keys), tuple(k[1] for k in keys),
                                     tuple(cfg[k] for k in keys), (1 << len(keys)) - 1, malive, p))
            Wn = W
        return f * (Wn[0] if Wn is not None else 1.0)


def low_weight_stabs(T, n, wmax=8):
    T = np.asarray(T, np.uint8) % 2
    w = lambda v: int(((v[:n] | v[n:]) != 0).sum())
    out = {r.tobytes(): r for r in T if w(r) <= wmax}
    for a in range(len(T)):
        for b in range(a + 1, len(T)):
            s = T[a] ^ T[b]
            if w(s) <= wmax:
                out.setdefault(s.tobytes(), s)
    return np.array(list(out.values()), np.uint8)


def _modifications(tab, stabs, i, target, dmax):
    """(mx, mz, region) that keep route i a g-SPF pair with the same anticommuting set."""
    from gcd.unheralded import core as U
    n = tab.n
    x0, z0 = tab.xs[i], tab.zs[i]
    anti0 = tab.anti[i]
    z = np.zeros_like(stabs)
    xs = np.vstack([tab.xs, x0 ^ stabs, np.repeat(x0[None], len(stabs), 0), x0 ^ stabs])
    zs = np.vstack([tab.zs, np.repeat(z0[None], len(stabs), 0), z0 ^ stabs, z0 ^ stabs])
    V = U.OperatorTable(xs, zs, n, tab.g, target)
    dx, dz = V.xs ^ x0, V.zs ^ z0
    D = (dx[:, :n] | dx[:, n:] | dz[:, :n] | dz[:, n:]).astype(bool)
    ok = (V.anti == anti0).all(1) & ~(D & anti0).any(1) & D.any(1) & (D.sum(1) <= dmax)
    seen, out = set(), []
    for k in np.flatnonzero(ok)[np.argsort(D[ok].sum(1), kind="stable")]:
        # same effect (region, Paulis and used qubits on it) = same block configuration
        key = (D[k].tobytes(), (V.basis[k] * D[k]).tobytes(), (V.supp[k] & D[k]).tobytes())
        if key not in seen:
            seen.add(key)
            out.append((dx[k], dz[k], D[k]))
    return out


def _distances(stabs, n, src):
    """Hop distance from the qubits in `src` through shared low-weight stabiliser supports."""
    nb = [set() for _ in range(n)]
    for s in stabs:
        sup = np.flatnonzero(s[:n] | s[n:])
        for a in sup:
            nb[a].update(int(b) for b in sup)
    d = np.full(n, 10 ** 6)
    dq = deque()
    for q in np.flatnonzero(src):
        d[q] = 0
        dq.append(int(q))
    while dq:
        a = dq.popleft()
        for b in nb[a]:
            if d[b] > d[a] + 1:
                d[b] = d[a] + 1
                dq.append(b)
    return d


def _slots(mods, dist, width, offset, cmax, pcap):
    pos = [float(dist[m[2]].mean()) for m in mods]
    bands = {}
    for k, x in enumerate(pos):
        bands.setdefault(int((x + offset) // width), []).append(k)
    slots, wins = [], []
    for b in sorted(bands):
        old = np.zeros(len(dist), bool)
        for w in wins[:-1]:
            old |= w
        w = np.zeros(len(dist), bool)
        s = []
        for k in bands[b]:                         # smallest regions first (mods are sorted)
            D = mods[k][2]
            if (D & old).any() or len(s) >= cmax - 1 or (w | D).sum() > pcap:
                continue
            s.append(k)
            w |= D
        if s:
            slots.append(s)
            wins.append(w)
    return slots


def _windows_ok(wins):
    """Every qubit lies in at most two windows, and those are consecutive."""
    cnt = np.zeros(len(wins[0]), int)
    for w in wins:
        cnt += w
    if (cnt > 2).any():
        return False
    for a in range(len(wins)):
        for b in range(a + 2, len(wins)):
            if (wins[a] & wins[b]).any():
                return False
    return True


def _packed_slots(tab, i, mods, target, p, pcap, ccap, nvar, tie=0):
    """V_A's patches as slots: single regions and overlapping pairs (<= pcap qubits), each
    with the modifications inside it, packed disjointly by greedy gain over the frame.
    Only the `nvar` smallest modifications are used, as in V_A."""
    used0 = tab.supp[i] & ~tab.anti[i]
    if target is not None:
        used0 = used0.copy()
        used0[target] = False
    Ds = [m[2] for m in mods[:nvar]]
    regions = {}
    for a, da in enumerate(Ds):
        regions.setdefault(da.tobytes(), da)
        for db in Ds[a + 1:]:
            if (da & db).any() and (da | db).sum() <= pcap:
                regions.setdefault((da | db).tobytes(), da | db)
    Dm = np.array(Ds) if Ds else np.zeros((0, tab.n), bool)
    scored = []
    for m in regions.values():
        inside = np.flatnonzero(~(Dm & ~m).any(1))[:ccap - 1].tolist()
        F = ChainFamily(tab, i, mods, [inside], target)
        try:
            W = F.value({}, 0, p)
        except TooBig:
            continue
        W /= (1 - p) ** (F.nanti + len(F.frame))
        g = W / (1 - p) ** int((m & used0).sum())
        if g > 1 + 1e-12:
            scored.append((g, m, inside))
    # equal gains are common (symmetric lattices) and the greedy packing is sensitive to how
    # they are broken: tie 0 prefers more choices, 1 fewer qubits, 2 keeps generation order
    ties = (lambda t: (-len(t[2]), int(t[1].sum())), lambda t: (int(t[1].sum()), -len(t[2])), lambda t: ())
    scored.sort(key=lambda t: (-round(t[0], 10),) + ties[tie](t))
    taken = np.zeros(tab.n, bool)
    slots, wins = [], []
    for g, m, inside in scored:
        if (m & taken).any():
            continue
        taken |= m
        slots.append(list(inside))
        wins.append(m.copy())
    return slots, wins


def _extend(tab, i, mods, slots, wins, target, p, cmax, bcap, next_):
    """Greedily add unused modifications that overlap neighbouring windows, kept only if the
    root value improves (deferring a shared qubit can also cost, so this is not monotone)."""
    F = ChainFamily(tab, i, mods, slots, target)
    best = F.value({}, 0, p)
    if not slots:
        return slots, F, best
    inuse = {k for s in slots for k in s}
    for k in range(min(len(mods), next_)):
        if k in inuse:
            continue
        D = mods[k][2]
        hit = [j for j, w in enumerate(wins) if (w & D).any()]
        cands = sorted(set(hit) | {j + d for j in hit for d in (-1, 1)}) if hit else range(len(slots))
        top = None
        for j in cands:
            if not 0 <= j < len(slots) or len(slots[j]) >= cmax - 1:
                continue
            w2 = wins[:j] + [wins[j] | D] + wins[j + 1:]
            if not _windows_ok(w2):
                continue
            s2 = slots[:j] + [slots[j] + [k]] + slots[j + 1:]
            F2 = ChainFamily(tab, i, mods, s2, target)
            if max(len(b[0]) for b in F2.blocks) > bcap:
                continue
            try:
                v = F2.value({}, 0, p)
            except TooBig:
                continue
            if v > best + 1e-9 and (top is None or v > top[0]):
                top = (v, s2, w2, F2)
        if top is not None:
            best, slots, wins, F = top
            inuse.add(k)
    return slots, F, best


def build(tab, stabs, gens, target, p, nbase=12, dmax=8, cmax=20, pcap=10, ccap=16, bcap=12, nextend=6,
          nvar=120, next_=240):
    """Best chain family by root value. Seeds: V_A's disjoint packing (ordered along the
    distance from the anticommuting qubits) and the distance bandings; the `nextend` best
    seeds are then extended with overlapping modifications. V_chain >= V_A by construction.
    `stabs` supply the modifications, `gens` (the generators alone) the distances."""
    seeds = []
    for i in np.argsort(tab.weights, kind="stable")[:nbase]:
        i = int(i)
        mods = _modifications(tab, stabs, i, target, dmax)
        dist = _distances(gens, tab.n, tab.anti[i])
        for tie in range(3):
            slots, wins = _packed_slots(tab, i, mods, target, p, pcap, ccap, nvar, tie)
            order = np.argsort([dist[w].mean() for w in wins], kind="stable")
            slots, wins = [slots[o] for o in order], [wins[o] for o in order]
            F = ChainFamily(tab, i, mods, slots, target)
            seeds.append((F.value({}, 0, p), i, mods, slots, wins))   # disjoint patches: already valued
        seen = set()
        for width, offset in _BANDS:
            sl = _slots(mods, dist, width, offset, cmax, pcap)
            key = tuple(map(tuple, sl))
            if key in seen or not sl:
                continue
            seen.add(key)
            ws = [np.any([mods[k][2] for k in s], axis=0) for s in sl]
            F = ChainFamily(tab, i, mods, sl, target)
            try:
                seeds.append((F.value({}, 0, p), i, mods, sl, ws))
            except TooBig:
                pass
    seeds.sort(key=lambda t: -round(t[0], 10))
    best, fam = -1.0, None
    for v0, i, mods, slots, wins in seeds[:nextend]:
        _, F, v = _extend(tab, i, mods, slots, wins, target, p, cmax, bcap, next_)
        if v > best:
            best, fam = v, F
    return fam, best
