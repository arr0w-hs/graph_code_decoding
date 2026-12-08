"""Family fallback bound V_fam <= V*: L with compatible routes completed together.

Priority list of families F_1..F_m, each a set of pairwise compatible routes.
The fallback policy follows the highest-priority family not known dead with
one plan for all its members (their union, in the agreed bases), measuring
its safe qubits first -- not conflicting with any listed route outside the
family, not anticommuting for the member -- abandons the family once every
member has shown a loss, and stops when a family completes (success iff some
member survives). Member r of F_k is credited when r survives, the members
before it in F_k do not, and every member s of every earlier family has a loss
in its safe set D_s = R_s minus (K_F u A_s). Conditioning on R_r alive, the
other two events are increasing, so Harris gives

  V_fam = sum_k sum_{r in F_k} (1-p)^|R_r|
            * [1 - U({R_r' minus R_r : r' before r in F_k})]     (exact, incl.-excl.)
            * prod_{j<k} prod_{s in F_j} (1 - (1-p)^|D_s minus R_r|)   <=  V*.

All families singletons: V_fam = L. One family: the inner factors telescope to
U(F_1), the cluster value of that family, exactly.

Routes: up to `fm` coverage-picked (from the `fscan` lightest). Families: greedy
colouring of the conflict graph in pick order, at most `fsize` members each.
Family order: greedy on V_fam itself, from each of `seeds` starting families;
the best is taken. K_F is taken over all picked routes outside F, which only
shrinks safe sets, so the bound holds for every order considered.
"""
import numpy as np

from gcd.unheralded import core as U
from . import lsafe
from . import static


class FamilyPolicy(lsafe.LSafePolicy):
    def __init__(self, table, *a, fm=20, fscan=128, fsize=10, fseeds=4, **kw):
        self.fm, self.fscan, self.fsize, self.fseeds = fm, fscan, fsize, fseeds
        super().__init__(table, *a, **kw)

    @staticmethod
    def _score(order, fams, R, D, q, p, inner):
        """V_fam of the families in `order` (indices into fams)."""
        tot = 0.0
        prev = []                                  # safe sets of earlier families' members
        for f in order:
            members = fams[f]
            for i, r in enumerate(members):
                key = (f, i)
                if key not in inner:               # exact within-family factor
                    if i == 0:
                        inner[key] = 1.0
                    else:
                        sets = R[members[:i]] & ~R[r]
                        inner[key] = 0.0 if (sets == 0).any() else 1.0 - U.union_exact(sets, p, m=len(sets))
                t = q ** float(U.popcount(R[r])) * inner[key]
                if t > 0.0 and prev:
                    t *= float(np.prod(1.0 - q ** U.popcount(np.array(prev) & ~R[r]).astype(float)))
                tot += t
            prev.extend(D[members].tolist())
        return min(tot, 1.0)

    def vfam(self, live, clear, p):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return 0.0
        r = self.req0[idx] & ~clear
        if (U.popcount(r) == 0).any():
            return 1.0
        sel = idx[static.coverage_pick_idx(r, p, self.fm, self.fscan)]
        R = self.req0[sel] & ~clear
        pl = self.planes[:, sel] & ~clear
        A = pl[3]
        sup = self.sup0[sel] & ~clear
        shared = sup[:, None] & sup[None, :]
        Kmat = np.zeros(shared.shape, np.int64)
        for b in range(4):
            Kmat |= (pl[b][:, None] ^ pl[b][None, :]) & shared
        np.fill_diagonal(Kmat, 0)
        conflict = Kmat != 0
        # greedy colouring in pick order: families of pairwise compatible routes
        fams = []
        for i in range(len(sel)):
            for F in fams:
                if len(F) < self.fsize and not conflict[i, F].any():
                    F.append(i)
                    break
            else:
                fams.append([i])
        fam_of = np.empty(len(sel), int)
        for f, F in enumerate(fams):
            fam_of[F] = f
        # conflict qubits of each family with picked routes outside it
        KF = np.zeros(len(fams), np.int64)
        for f, F in enumerate(fams):
            out = fam_of != f
            KF[f] = np.bitwise_or.reduce(Kmat[np.ix_(F, np.flatnonzero(out))], axis=None) if out.any() else 0
        D = R & ~KF[fam_of] & ~A
        fams = [np.array(F) for F in fams]
        q = 1.0 - p
        inner = {}
        best = 0.0
        starts = sorted(range(len(fams)), key=lambda f: -self._score([f], fams, R, D, q, p, inner))[:self.fseeds]
        for s0 in starts:
            order, cur = [s0], self._score([s0], fams, R, D, q, p, inner)
            rest = [f for f in range(len(fams)) if f != s0]
            while rest:
                vals = [self._score(order + [f], fams, R, D, q, p, inner) for f in rest]
                j = int(np.argmax(vals))
                if vals[j] <= cur + 1e-15:
                    break
                cur = vals[j]
                order.append(rest.pop(j))
            best = max(best, cur)
        return best

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.vfam(live, clear, p)
        return super()._branch_value(live, clear, p, depth)


class EffLpxPolicy(FamilyPolicy):
    """Efficiency-weighted lpx: lpx(pool) * V_fam(S) / U(S).

    S is the `fm` routes V_fam picks (coverage pick), U(S) their exact union.
    The ratio is the fraction of the top routes' survival a commitment-
    respecting fallback policy realises: 1 for compatible routes, small for a
    web of conflicts. An estimate of V*, not a certified bound. The stop value
    is lpx of the finished routes (nothing is left to commit).
    """

    def __init__(self, table, *a, fm=16, **kw):
        super().__init__(table, *a, fm=fm, **kw)

    def _value(self, r, p):
        return U.union_lpx(r, p) if r.size else 0.0

    def eff(self, live, clear, p):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            return 0.0
        r = self.req0[idx] & ~clear
        if (U.popcount(r) == 0).any():
            return 1.0
        sel = static.coverage_pick_idx(r, p, self.fm, self.fscan)
        us = U.union_exact(r[sel], p, m=len(sel))
        ratio = min(1.0, self.vfam(live, clear, p) / us) if us > 0 else 0.0
        return U.union_lpx(r, p) * ratio

    def _branch_value(self, live, clear, p, depth):
        if depth <= 1:
            return self.eff(live, clear, p)
        return super()._branch_value(live, clear, p, depth)
