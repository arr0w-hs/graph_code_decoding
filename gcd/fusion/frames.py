"""Adaptive logical fusion with matched route frames (the FBQC objective).

A route (x, z) with output t carries an anticommuting pair (a, b) of Paulis at
t, its *frame*: localisation teleports the logical onto t with X -> a, Z -> b.
The fusion at t measures X_tX_t and Z_tZ_t (hence Y_tY_t), so it supplies the
factors a_A (x) a_B and b_A (x) b_B of the logical parities only when both codes
complete routes in the same frame. With different frames the outcome is a Bell
measurement up to a known local Clifford: fine for a repeater, not for a fusion
network that needs XX and ZZ. Routes completed by one measurement pattern always
share a frame, so the frame is a function of the bases a code ends up using.

`gcd.fusion.optimal` scores a success at t as V_t(H)^2 (codes independent,
frames ignored). Here the two codes are tracked jointly after the success:

  J_t(sA, sB) = max over (code, q, P) of
                eta * J_t(after measuring) + (1 - eta) * J_t(after losing q),
  J_t = 1 once both codes hold finished routes in a common frame,

with s = (live routes, measured qubits) per code. Before every step the live
sets are pruned to frames that are still live in *both* codes. Measurements may
alternate between the codes and depend on each other's outcomes. The fusion
phase is BPP's (fuse first, same failure basis in both codes) and is
re-optimised with J in place of V^2.

For larger codes the bracket  max_F V_F(H)^2 <= J <= V(H)^2  (both codes aiming
at one frame F, resp. codes independent) needs only single-code solves; the
fusion phase run with the lower end gives a certified lower bound on the FBQC
value (mode "lb"). Inside the exact J the same bracket is used as a shortcut:
where it closes, J is known without a joint search.

Checks: with all frames merged into one, J = V_A V_B and the solver reproduces
gcd.fusion.optimal exactly; J <= V^2 everywhere.

Usage: [EXACT=0] [LOSSES=0.1,0.2] python -m gcd.fusion.frames OUT.json nq [nq ...]
"""
import json
import os
import resource
import sys
import time

from gcd.fusion.optimal import PFAIL, Target, X_, Y_, Z_

LOSSES = [float(x) for x in os.environ.get("LOSSES", "0.01,0.05,0.1,0.2").split(",")]
MEM_GB = int(os.environ.get("MEM_GB", 4))
MAX_MEMO = int(os.environ.get("MAX_MEMO", 30_000_000))
FRAMES = [(a, b) for a in (X_, Z_, Y_) for b in (X_, Z_, Y_) if a != b]
FNAME = {X_: "X", Z_: "Z", Y_: "Y"}


class FrameTarget(Target):
    """Routes of output t (as in Target) plus a bitmask of the routes in each frame."""

    def __init__(self, tab_full, t, n, merge_frames=False):
        import numpy as np
        super().__init__(tab_full, t, n)
        sel = np.flatnonzero(tab_full.anti.sum(axis=1) == 1)
        xs, zs = tab_full.xs[sel], tab_full.zs[sel]
        a = xs[:, t] + 2 * xs[:, n + t]
        b = zs[:, t] + 2 * zs[:, n + t]
        self.fm = []
        for F in ([None] if merge_frames else FRAMES):
            m = 0
            for k in range(self.K):
                if F is None or (int(a[k]), int(b[k])) == F:
                    m |= 1 << k
            self.fm.append(m)
        assert sum(bin(m).count("1") for m in self.fm) == self.K


class Solver:
    def __init__(self, T, n, loss, pfail=PFAIL, merge_frames=False):
        from gcd.unheralded import core as U
        self.n, self.eta, self.eps = n, 1 - loss, loss
        ok = self.eta ** (1 / pfail)
        self.p_s, self.p_f, self.p_l = ok * (1 - pfail), ok * pfail, 1 - ok
        self.tg = [FrameTarget(U.OperatorTable.enumerate_all(T, 3, target_qubit=t), t, n,
                               merge_frames) for t in range(n)]
        self.mV = [dict() for _ in range(n)]
        self.mJ = [dict() for _ in range(n)]
        self.mW = {}
        self.count = 0
        self.shortcuts = self.searched = 0

    def _tick(self):
        self.count += 1
        if self.count > MAX_MEMO:
            raise MemoryError("memo cap")

    # ---- one code -----------------------------------------------------------
    def rel(self, tt, live):
        """Qubits (other than t) that some live route needs."""
        m = 0
        for q in range(self.n):
            if q != tt.t and live & ~tt.notneed[q]:
                m |= 1 << q
        return m

    def finished(self, tt, live, done):
        """Live routes whose needed qubits are all measured."""
        fin = live
        for q in range(self.n):
            if q != tt.t and not (done >> q) & 1:
                fin &= tt.notneed[q]
        return fin

    def moves(self, tt, live, done):
        """[(q, [(P, live if q survives)], live if q is lost)] for useful measurements."""
        out = []
        for q in range(self.n):
            if q == tt.t or (done >> q) & 1:
                continue
            need = live & ~tt.notneed[q]
            if not need:
                continue
            al = [(P, live & tt.keep[q][P]) for P in (X_, Z_, Y_) if need & tt.keep[q][P]]
            out.append((q, al, live & tt.notouch[q]))
        return out

    def V(self, t, live, done):
        """Single-code optimum, frames ignored (as gcd.fusion.optimal)."""
        if live == 0:
            return 0.0
        tt = self.tg[t]
        done &= self.rel(tt, live)
        if self.finished(tt, live, done):
            return 1.0
        key = (live, done)
        hit = self.mV[t].get(key)
        if hit is not None:
            return hit
        best = 0.0
        for q, al, dead in self.moves(tt, live, done):
            vd = self.V(t, dead, done)
            for P, la in al:
                v = self.eta * self.V(t, la, done | (1 << q)) + self.eps * vd
                if v > best:
                    best = v
        self.mV[t][key] = best
        self._tick()
        return best

    # ---- both codes, frames matched ------------------------------------------
    def prune(self, tt, la, lb):
        allowed = 0
        for m in tt.fm:
            if la & m and lb & m:
                allowed |= m
        return la & allowed, lb & allowed

    def J(self, t, la, da, lb, db):
        tt = self.tg[t]
        la, lb = self.prune(tt, la, lb)
        if la == 0:
            return 0.0
        da &= self.rel(tt, la)
        db &= self.rel(tt, lb)
        fa, fb = self.finished(tt, la, da), self.finished(tt, lb, db)
        if fa and fb and any(fa & m and fb & m for m in tt.fm):
            return 1.0
        sa, sb = (la, da), (lb, db)
        key = (sa, sb) if sa <= sb else (sb, sa)
        hit = self.mJ[t].get(key)
        if hit is not None:
            return hit
        # bracket: both codes aiming at one frame F <= J <= codes independent
        ub = self.V(t, la, da) * self.V(t, lb, db)
        lo = max(self.V(t, la & m, da) * self.V(t, lb & m, db) for m in tt.fm)
        if ub - lo <= 1e-13:
            self.shortcuts += 1
            self.mJ[t][key] = ub
            return ub
        self.searched += 1
        best = 0.0
        for side in (0, 1):
            if side == 1 and sa == sb:
                break                                   # symmetric: side 0 covers it
            live, done = (la, da) if side == 0 else (lb, db)
            for q, al, dead in self.moves(tt, live, done):
                if side == 0:
                    vd = self.J(t, dead, da, lb, db)
                else:
                    vd = self.J(t, la, da, dead, db)
                for P, lq in al:
                    if side == 0:
                        v = self.eta * self.J(t, lq, da | (1 << q), lb, db) + self.eps * vd
                    else:
                        v = self.eta * self.J(t, la, da, lq, db | (1 << q)) + self.eps * vd
                    if v > best:
                        best = v
                if best >= ub - 1e-15:
                    break
            if best >= ub - 1e-15:
                break
        self.mJ[t][key] = best
        self._tick()
        return best

    # ---- fusion phase (BPP's protocol) ----------------------------------------
    def success_value(self, t, live, done, mode):
        """Value of a success at t: "rep" V^2 (frames free), "fbqc" exact J
        (frames matched), "lb" max_F V_F^2 (both codes aim at one frame)."""
        if mode == "rep":
            return self.V(t, live, done) ** 2
        if mode == "fbqc":
            return self.J(t, live, done, live, done)
        return max(self.V(t, live & m, done) ** 2 for m in self.tg[t].fm)

    def W(self, used, lives, done, mode="fbqc"):
        key = (used, done, lives, mode)
        hit = self.mW.get(key)
        if hit is not None:
            return hit
        n, best = self.n, 0.0
        for t in range(n):
            if (used >> t) & 1 or lives[t] == 0:
                continue
            vs = self.success_value(t, lives[t], done, mode)
            if vs == 0.0:
                continue
            u2 = used | (1 << t)
            ll = tuple(0 if (u2 >> s) & 1 else lives[s] & self.tg[s].notouch[t] for s in range(n))
            base = self.p_s * vs + self.p_l * self.W(u2, ll, done, mode)
            vf = 0.0
            for P in (X_, Z_, Y_):
                lf = tuple(0 if (u2 >> s) & 1 else lives[s] & self.tg[s].keep[t][P] for s in range(n))
                vf = max(vf, self.W(u2, lf, done | (1 << t), mode))
            v = base + self.p_f * vf
            if v > best:
                best = v
        self.mW[key] = best
        self._tick()
        return best

    def root(self, mode="fbqc"):
        return self.W(0, tuple(tt.all for tt in self.tg), 0, mode)

    def first_action(self, mode="fbqc"):
        lives, n = tuple(tt.all for tt in self.tg), self.n
        best, arg = -1.0, None
        for t in range(n):
            vs = self.success_value(t, lives[t], 0, mode)
            if vs == 0.0:
                continue
            u2 = 1 << t
            ll = tuple(0 if s == t else lives[s] & self.tg[s].notouch[t] for s in range(n))
            for P in (X_, Z_, Y_):
                lf = tuple(0 if s == t else lives[s] & self.tg[s].keep[t][P] for s in range(n))
                v = self.p_s * vs + self.p_l * self.W(u2, ll, 0, mode) + self.p_f * self.W(u2, lf, 1 << t, mode)
                if v > best + 1e-12:
                    best, arg = v, f"{t}{FNAME[P]}"
        return arg


def tableau(nq):
    import numpy as np
    import networkx as nx
    import stabiliser_code as sc
    import tableau as ta
    from gcd.fusion import graphs as BG
    adj = nx.to_numpy_array(BG.graph(nq), nodelist=range(nq), dtype=np.uint16)
    return np.asarray(ta.to_gf2_tableau(sc.create_graph_code(adj, code_node=0)[2]), dtype=np.uint8)


def job(nq, loss, exact=True):
    sys.setrecursionlimit(20000)
    T = tableau(nq)
    n = T.shape[1] // 2
    t0 = time.perf_counter()
    S = Solver(T, n, loss)
    out = dict(nq=nq, loss=loss)
    try:
        out["repeater"] = S.root("rep")                    # = gcd.fusion.optimal
        out["fbqc_lb"] = S.root("lb")                      # certified lower bound on fbqc
        out["routes_per_frame"] = [[bin(m).count("1") for m in tt.fm] for tt in S.tg]
        if exact:
            out["fbqc"] = S.root("fbqc")
            out["first_repeater"], out["first_fbqc"] = S.first_action("rep"), S.first_action("fbqc")
    except MemoryError as e:
        out["error"] = repr(e)
    out["states"], out["seconds"] = S.count, time.perf_counter() - t0
    out["J_shortcut"], out["J_searched"] = S.shortcuts, S.searched
    return out


if __name__ == "__main__":
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (MEM_GB << 30, MEM_GB << 30))
    fn = sys.argv[1]
    res = json.load(open(fn)) if os.path.exists(fn) else []
    have = {(r["nq"], r["loss"]) for r in res if "error" not in r}
    for nq in map(int, sys.argv[2:]):
        for l in LOSSES:
            if (nq, l) in have:
                continue
            r = job(nq, l, exact=os.environ.get("EXACT", "1") == "1")
            res = [x for x in res if (x["nq"], x["loss"]) != (nq, l)] + [r]
            json.dump(sorted(res, key=lambda x: (x["nq"], x["loss"])), open(fn, "w"), indent=1)
            print(nq, l, "repeater", round(r.get("repeater", -1), 6), "fbqc_lb", round(r.get("fbqc_lb", -1), 6),
                  "fbqc", round(r.get("fbqc", -1), 6), "J shortcut/searched", r["J_shortcut"], r["J_searched"],
                  "first", r.get("first_repeater"), r.get("first_fbqc"), "states", r["states"],
                  round(r["seconds"], 1), r.get("error", ""), flush=True)
