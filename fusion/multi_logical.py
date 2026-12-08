"""Adaptive logical fusion for resource states that encode k logicals jointly.

Code: progenitor graph with input nodes 0..k-1 (no input-input edges) and N code
nodes. Stabilisers = graph stabilisers acting trivially on the inputs; logical
X_j / Z_j = graph stabilisers carrying X / Z on input j only (restricted to the
code qubits). Two identical copies R, R' are fused qubit q <-> q (matched; the
pairing study showed this is optimal for identical single-logical codes).

Protocol (fuse-first, as BPP, now for k logicals):
  fusion phase  fuse untouched q: success eta^2(1-pf) -> q fused; loss 1-eta^2
                -> q dead; failure eta^2 pf -> q measured in basis b (chosen, same
                in both copies). Continue until k fusions succeeded.
  Pauli phase   each copy independently measures single qubits until it holds a
                route for every logical: logical j gets one fused qubit f_j as
                output (assignment chosen afterwards), route j anticommutes only
                on f_j, all routes agree (same Pauli or I) on every measured qubit.
Value after the fusions = V(H)^2 (copies independent, histories identical).

At a fused qubit f_j the route of another logical i must
  conservative  act as I (always valid), or
  optimistic    may carry any Pauli (the Bell measurement there contains P x P;
                valid only if both copies use the same Pauli there, so V_opt^2 is
                an upper bound).
Route frames at the output are ignored, as in bpp_optimal / BPP.
"""
import itertools, os, sys, time, resource, json
import numpy as np

PF = 0.5
I_, X_, Z_, Y_ = 0, 1, 2, 3


# ---------------------------------------------------------------- GF(2) helpers
def gf2_solve_rows(A, targets):
    """A (r, m) rows; returns (null, sols): null = basis of {c : cA = 0},
    sols[i] = some c with cA = targets[i] (or None)."""
    A = np.asarray(A, dtype=np.uint8) % 2
    r, m = A.shape
    M = np.concatenate([A, np.eye(r, dtype=np.uint8)], axis=1)   # track combos
    piv_rows, row = [], 0
    for col in range(m):
        p = next((i for i in range(row, r) if M[i, col]), None)
        if p is None:
            continue
        M[[row, p]] = M[[p, row]]
        for i in range(r):
            if i != row and M[i, col]:
                M[i] ^= M[row]
        piv_rows.append((row, col))
        row += 1
    null = M[row:, m:].copy()
    sols = []
    for t in targets:
        t = np.asarray(t, dtype=np.uint8).copy()
        c = np.zeros(r, dtype=np.uint8)
        for prow, col in piv_rows:
            if t[col]:
                t ^= M[prow, :m]
                c ^= M[prow, m:]
        sols.append(c if not t.any() else None)
    return null, sols


def code_from_graph(adj, k):
    """Returns (S, logicals) on the N code qubits as (x|z) uint8 rows.
    logicals[j] = (Xbar_j, Zbar_j). None if the inputs do not give k logicals."""
    adj = np.asarray(adj, dtype=np.uint8)
    V = adj.shape[0]
    N = V - k
    G = np.concatenate([np.eye(V, dtype=np.uint8), adj], axis=1)   # K_v = X_v Z_N(v)
    inp = list(range(k))
    cols = inp + [V + i for i in inp]
    A = G[:, cols]
    targets = []
    for j in range(k):
        for part in (0, 1):                     # X on input j, then Z on input j
            t = np.zeros(2 * k, dtype=np.uint8)
            t[part * k + j] = 1
            targets.append(t)
    null, sols = gf2_solve_rows(A, targets)
    if any(s is None for s in sols):
        return None
    code_cols = list(range(k, V)) + list(range(V + k, 2 * V))
    S = (null @ G % 2)[:, code_cols]
    # reduce S to independent rows
    S = S[np.any(S, axis=1)]
    _, _ = None, None
    S = rref_rows(S)
    if S.shape[0] != N - k:
        return None
    logs = []
    for j in range(k):
        xl = (sols[2 * j] @ G % 2)[code_cols]
        zl = (sols[2 * j + 1] @ G % 2)[code_cols]
        # the input X_j part comes from K_{input}: that maps to which logical is irrelevant;
        # we only need an anticommuting pair for logical j
        logs.append((xl, zl))
    return S, logs


def rref_rows(A):
    A = np.asarray(A, dtype=np.uint8).copy() % 2
    r, m = A.shape
    row = 0
    for col in range(m):
        p = next((i for i in range(row, r) if A[i, col]), None)
        if p is None:
            continue
        A[[row, p]] = A[[p, row]]
        for i in range(r):
            if i != row and A[i, col]:
                A[i] ^= A[row]
        row += 1
    return A[:row]


def paulis(v, N):
    return (v[:N] + 2 * v[N:]).astype(np.uint8)   # I=0 X=1 Z=2 Y=3


# ---------------------------------------------------------------- routes
def routes(S, xl, zl, N):
    """All (x, z) with x = xl*S, z = zl*S anticommuting on exactly one qubit.
    Returns dict t -> set of requirement tuples (common Pauli off t, 0 at t)."""
    R = S.shape[0]
    B = ((np.arange(1 << R)[:, None] >> np.arange(R)) & 1).astype(np.uint8)
    span = B @ S % 2
    Xs = paulis(((xl[None, :] ^ span) % 2).T, N).T if False else None
    xs = (xl[None, :] ^ span) % 2
    zs = (zl[None, :] ^ span) % 2
    px = xs[:, :N] + 2 * xs[:, N:]
    pz = zs[:, :N] + 2 * zs[:, N:]
    out = {t: set() for t in range(N)}
    for a in range(px.shape[0]):
        x = px[a]
        anti = (x[None, :] != 0) & (pz != 0) & (x[None, :] != pz)
        cnt = anti.sum(axis=1)
        for b in np.flatnonzero(cnt == 1):
            t = int(np.flatnonzero(anti[b])[0])
            req = np.where(x != 0, x, pz[b]).astype(np.uint8)
            req[t] = 0
            out[t].add(tuple(int(v) for v in req))
    return out


def minimal(reqs):
    """Drop requirement vectors dominated by a compatible subset."""
    reqs = sorted(set(reqs), key=lambda r: sum(v != 0 for v in r))
    keep = []
    for r in reqs:
        if any(all(a == 0 or a == b for a, b in zip(s, r)) for s in keep):
            continue
        keep.append(r)
    return keep


class Code:
    def __init__(self, adj, k, optimistic=False):
        res = code_from_graph(adj, k)
        if res is None:
            raise ValueError("inputs do not define k logicals")
        S, logs = res
        self.k, self.N = k, S.shape[1] // 2
        self.R = [routes(S, xl, zl, self.N) for xl, zl in logs]   # R[j][t]
        self.optimistic = optimistic
        self.jcache = {}

    def joint(self, fused):
        """Minimal joint requirement vectors for the fused set (sorted tuple)."""
        hit = self.jcache.get(fused)
        if hit is not None:
            return hit
        N, k = self.N, self.k
        out = []
        for perm in itertools.permutations(fused):      # perm[j] = output of logical j
            partial = [tuple([0] * N)]
            ok = True
            for j in range(k):
                f = perm[j]
                new = []
                for r in self.R[j][f]:
                    if not self.optimistic and any(r[g] for g in perm if g != f):
                        continue
                    for p in partial:
                        c = list(p)
                        bad = False
                        for q in range(N):
                            if q in perm:
                                continue
                            a, b = p[q], r[q]
                            if a and b and a != b:
                                bad = True
                                break
                            c[q] = a or b
                        if not bad:
                            new.append(tuple(c))
                partial = minimal(new)
                if not partial:
                    ok = False
                    break
            if ok:
                out.extend(partial)
        out = minimal([tuple(0 if q in fused else v for q, v in enumerate(r)) for r in out])
        self.jcache[fused] = out
        return out


# ---------------------------------------------------------------- MDP
class Solver:
    """status per qubit: 0 untouched, 1/2/3 measured X/Z/Y, 4 lost, 5 fused."""

    def __init__(self, code, loss):
        self.c = code
        self.N, self.k = code.N, code.k
        self.eta, self.eps = 1 - loss, loss
        ok = self.eta ** 2
        self.ps, self.pf, self.pl = ok * (1 - PF), ok * PF, 1 - ok
        self.masks = {}
        self.Vm = {}
        self.Wm = {}

    def tables(self, fused):
        hit = self.masks.get(fused)
        if hit is not None:
            return hit
        J = self.c.joint(fused)
        N = self.N
        keep = [[0] * 4 for _ in range(N)]
        notneed = [0] * N
        for i, r in enumerate(J):
            b = 1 << i
            for q in range(N):
                if r[q] == 0:
                    notneed[q] |= b
                    for P in (1, 2, 3):
                        keep[q][P] |= b
                else:
                    keep[q][r[q]] |= b
        t = (len(J), keep, notneed)
        self.masks[fused] = t
        return t

    def V(self, fused, live, done):
        """Pauli phase, one copy. done: measured qubits (bitmask)."""
        if live == 0:
            return 0.0
        K, keep, notneed = self.tables(fused)
        N = self.N
        fin = live
        need = 0            # untouched qubits some live route needs
        rel = 0             # all qubits some live route needs
        for q in range(N):
            if live & ~notneed[q]:
                rel |= 1 << q
                if not (done >> q) & 1:
                    need |= 1 << q
            if not (done >> q) & 1:
                fin &= notneed[q]
        if fin:
            return 1.0
        key = (fused, live, done & rel)
        hit = self.Vm.get(key)
        if hit is not None:
            return hit
        best = 0.0
        for q in range(N):
            if not (need >> q) & 1:
                continue
            dead = live & notneed[q]
            vd = None
            for P in (1, 2, 3):
                al = live & keep[q][P]
                if (al & ~notneed[q]) == 0:
                    continue
                if vd is None:
                    vd = self.V(fused, dead, done | (1 << q))
                v = self.eta * self.V(fused, al, done | (1 << q)) + self.eps * vd
                if v > best:
                    best = v
            if best >= 1.0:
                break
        self.Vm[key] = best
        return best

    def terminal(self, st):
        fused = tuple(q for q in range(self.N) if st[q] == 5)
        K, keep, notneed = self.tables(fused)
        live = (1 << K) - 1
        done = 0
        for q, s in enumerate(st):
            if s in (1, 2, 3):
                live &= keep[q][s]
                done |= 1 << q
            elif s == 4:
                live &= notneed[q]
                done |= 1 << q
        v = self.V(fused, live, done)
        return v * v

    def W(self, st):
        hit = self.Wm.get(st)
        if hit is not None:
            return hit
        nf = sum(1 for s in st if s == 5)
        if nf == self.k:
            v = self.terminal(st)
            self.Wm[st] = v
            return v
        best = 0.0
        for q in range(self.N):
            if st[q]:
                continue
            l = list(st)
            l[q] = 5
            vs = self.W(tuple(l))
            l[q] = 4
            vl = self.W(tuple(l))
            vf = 0.0
            for P in (1, 2, 3):
                l[q] = P
                vf = max(vf, self.W(tuple(l)))
            v = self.ps * vs + self.pl * vl + self.pf * vf
            if v > best:
                best = v
        self.Wm[st] = best
        return best

    def root(self):
        return self.W(tuple([0] * self.N))


def p_succ(adj, k, loss, optimistic=False):
    sys.setrecursionlimit(100000)
    S = Solver(Code(adj, k, optimistic), loss)
    return S.root(), len(S.Wm) + len(S.Vm)
