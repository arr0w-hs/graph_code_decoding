"""Step 3: our unheralded-SPF value functions as policies for BPP's adaptive fusion protocol.

Same protocol and route tables as bpp_optimal.py. A policy is built from a value
estimate f_t(live, done) of the single-code completion probability with output t:

  Pauli phase   (after the fusion at t succeeded, per code)
                depth 1: pick (q, P) maximising (1-e) f(alive child) + e f(dead child)
                depth 2: same with f replaced by one Bellman step on f
  fusion phase  ordered bound  L(H) = sum_k p_s (1-p_s)^(k-1) f_{t_k}(H + t_1..t_{k-1} dead)^2,
                outputs ordered greedily by f; with f = V_dc it is a certified lower
                bound on the optimum (earlier attempts treated as dead).
                Decision: the output t and failure basis b maximising
                  p_s f_t(H)^2 + p_l L(H + t lost) + p_f max_b L(H + t measured in b).

The policy's p_succ is evaluated exactly (recursion over all outcomes), so the
numbers are comparable with the optimum and with BPP's decoder.
f in {vdc, lpx, opt}: opt = exact single-code value (oracle, isolates the fusion-phase rule); vdc = FastDcPolicy.vdc (lower bound on V*), lpx = union_lpx of the
live routes (estimate of the pool survival U >= V*).

Usage: fusion_heuristics.py OUT.json [nq ...]
"""
import json, os, sys, time, resource
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpp_optimal import Target, PFAIL, X_, Z_, Y_

LOSSES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]
VARIANTS = [("vdc", 1, 1), ("vdc", 1, 2), ("lpx", 1, 1), ("lpx", 1, 2), ("opt", 1, 1), ("opt", 1, 2)]
MEM_GB = int(os.environ.get("MEM_GB", 3))


class Instance:
    def __init__(self, T, n, loss):
        import numpy as np
        import unheralded as U
        from value_policies import vdcfast
        self.np, self.U = np, U
        self.n, self.eps = n, loss
        eta = 1 - loss
        ok = eta ** (1 / PFAIL)
        self.p_s, self.p_f, self.p_l = ok * (1 - PFAIL), ok * PFAIL, 1 - ok
        self.tg, self.D = [], []
        for t in range(n):
            full = U.OperatorTable.enumerate_all(T, 3, target_qubit=t)
            sel = np.flatnonzero(full.anti.sum(axis=1) == 1)
            tab = U.OperatorTable(full.xs[sel], full.zs[sel], n, 3, t)
            tt = Target(full, t, n)
            assert tt.K == len(tab)
            self.tg.append(tt)
            self.D.append(vdcfast.FastDcPolicy(tab))
        self.fcache = {}

    # ---- value estimates -------------------------------------------------
    def _bool(self, live, K):
        np = self.np
        b = np.frombuffer(live.to_bytes((K + 7) // 8, "little"), dtype=np.uint8)
        return np.unpackbits(b, bitorder="little")[:K].astype(bool)

    def needed(self, tt, live):
        m = 0
        for q in range(self.n):
            if q != tt.t and live & ~tt.notneed[q]:
                m |= 1 << q
        return m

    def finished(self, tt, live, done):
        fin = live
        for q in range(self.n):
            if q != tt.t and not (done >> q) & 1:
                fin &= tt.notneed[q]
        return fin != 0

    def f0(self, kind, t, live, done):
        if live == 0:
            return 0.0
        tt = self.tg[t]
        done &= self.needed(tt, live)
        key = (kind, t, live, done)
        v = self.fcache.get(key)
        if v is None:
            if self.finished(tt, live, done):
                v = 1.0
            else:
                lb = self._bool(live, tt.K)
                D = self.D[t]
                if kind == "opt":                    # oracle: exact single-code optimum
                    v = self.exact(t, live, done)
                elif kind == "vdc":
                    v = D.vdc(lb, self.np.int64(done), self.eps)
                else:
                    v = self.U.union_lpx((D.req0 & ~self.np.int64(done))[lb], self.eps)
            self.fcache[key] = v
        return v

    def exact(self, t, live, done):
        if live == 0:
            return 0.0
        tt = self.tg[t]
        done &= self.needed(tt, live)
        if self.finished(tt, live, done):
            return 1.0
        key = ("exact", t, live, done)
        v = self.fcache.get(key)
        if v is None:
            v = 0.0
            for q, P, la, ld, d2 in self.actions(t, live, done):
                v = max(v, (1 - self.eps) * self.exact(t, la, d2) + self.eps * self.exact(t, ld, done))
            self.fcache[key] = v
        return v

    def actions(self, t, live, done):
        tt = self.tg[t]
        out = []
        need = self.needed(tt, live)
        for q in range(self.n):
            if not (need >> q) & 1 or (done >> q) & 1:
                continue
            nd = live & ~tt.notneed[q]
            for P in (X_, Z_, Y_):
                if nd & tt.keep[q][P]:
                    out.append((q, P, live & tt.keep[q][P], live & tt.notouch[q], done | (1 << q)))
        return out

    def f(self, kind, depth, t, live, done):
        if depth <= 1:
            return self.f0(kind, t, live, done)
        key = (kind, depth, t, live, done & self.needed(self.tg[t], live))
        v = self.fcache.get(key)
        if v is None:
            if live == 0 or self.finished(self.tg[t], live, done):
                v = 0.0 if live == 0 else 1.0
            else:
                v = self.f0(kind, t, live, done) if kind == "vdc" else 0.0
                for q, P, la, ld, d2 in self.actions(t, live, done):
                    s = (1 - self.eps) * self.f(kind, depth - 1, t, la, d2) + self.eps * self.f(kind, depth - 1, t, ld, done)
                    v = max(v, s)
            self.fcache[key] = v
        return v

    # ---- Pauli phase: exact evaluation of the depth-d policy ---------------
    def pauli_eval(self, kind, depth, t, live, done, memo):
        if live == 0:
            return 0.0
        tt = self.tg[t]
        done &= self.needed(tt, live)
        if self.finished(tt, live, done):
            return 1.0
        key = (t, live, done)
        v = memo.get(key)
        if v is not None:
            return v
        best, arg = -1.0, None
        for a in self.actions(t, live, done):
            q, P, la, ld, d2 = a
            s = (1 - self.eps) * self.f(kind, depth, t, la, d2) + self.eps * self.f(kind, depth, t, ld, done)
            if s > best + 1e-12:
                best, arg = s, a
        if arg is None:
            v = 0.0
        else:
            q, P, la, ld, d2 = arg
            v = (1 - self.eps) * self.pauli_eval(kind, depth, t, la, d2, memo) \
                + self.eps * self.pauli_eval(kind, depth, t, ld, done, memo)
        memo[key] = v
        return v

    # ---- fusion phase ------------------------------------------------------
    def lost(self, used, lives, t):
        u2 = used | (1 << t)
        return u2, tuple(0 if (u2 >> s) & 1 else lives[s] & self.tg[s].notouch[t] for s in range(self.n))

    def failed(self, used, lives, t, P):
        u2 = used | (1 << t)
        return u2, tuple(0 if (u2 >> s) & 1 else lives[s] & self.tg[s].keep[t][P] for s in range(self.n))

    def ordered_bound(self, kind, depth, used, lives, done, cache):
        key = (used, lives, done)
        v = cache.get(key)
        if v is not None:
            return v
        acc, surv = 0.0, 1.0
        u, lv = used, lives
        while True:
            best, bt = 0.0, None
            for t in range(self.n):
                if (u >> t) & 1 or lv[t] == 0:
                    continue
                ft = self.f(kind, depth, t, lv[t], done)
                if ft > best:
                    best, bt = ft, t
            if bt is None:
                break
            acc += surv * self.p_s * best * best
            surv *= 1 - self.p_s
            u, lv = self.lost(u, lv, bt)
        cache[key] = acc
        return acc

    def q_scores(self, kind, depth, used, lives, done, leaf):
        """[(score, t, best failure basis)] with continuation values from `leaf`."""
        out = []
        for t in range(self.n):
            if (used >> t) & 1 or lives[t] == 0:
                continue
            ft = self.f(kind, depth, t, lives[t], done)
            if ft <= 0.0:
                continue
            ul, ll = self.lost(used, lives, t)
            s = self.p_s * ft * ft + self.p_l * leaf(ul, ll, done)
            bf, bb, seen = -1.0, None, set()
            for P in (X_, Z_, Y_):
                uf, lf = self.failed(used, lives, t, P)
                if lf in seen:
                    continue
                seen.add(lf)
                x = leaf(uf, lf, done | (1 << t))
                if x > bf + 1e-12:
                    bf, bb = x, P
            out.append((s + self.p_f * bf, t, bb))
        return out

    def fusion_eval(self, kind, depth, used, lives, done, memo, bcache, pmemo, look=1, mcache=None):
        key = (used, lives, done)
        v = memo.get(key)
        if v is not None:
            return v
        L = lambda u, l, d: self.ordered_bound(kind, depth, u, l, d, bcache)
        if mcache is None:
            mcache = {}

        def M(u, l, d):                       # one-step lookahead value on L
            k = (u, l, d)
            v = mcache.get(k)
            if v is None:
                sc = self.q_scores(kind, depth, u, l, d, L)
                v = max((x[0] for x in sc), default=0.0)
                mcache[k] = v
            return v

        best, arg = -1.0, None
        for s, t, bb in self.q_scores(kind, depth, used, lives, done, L if look <= 1 else M):
            if s > best + 1e-12:
                best, arg = s, (t, bb)
        if arg is None:
            v = 0.0
        else:
            t, P = arg
            e = self.pauli_eval(kind, depth, t, lives[t], done, pmemo)
            ul, ll = self.lost(used, lives, t)
            uf, lf = self.failed(used, lives, t, P)
            v = self.p_s * e * e + self.p_l * self.fusion_eval(kind, depth, ul, ll, done, memo, bcache, pmemo, look, mcache) \
                + self.p_f * self.fusion_eval(kind, depth, uf, lf, done | (1 << t), memo, bcache, pmemo, look, mcache)
        memo[key] = v
        return v

    def run(self, kind, depth, look=1):
        lives0 = tuple(tt.all for tt in self.tg)
        lb = self.ordered_bound(kind, depth, 0, lives0, 0, {})
        v = self.fusion_eval(kind, depth, 0, lives0, 0, {}, {}, {}, look)
        return v, lb


def job(nq, loss):
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (MEM_GB << 30, MEM_GB << 30))
    import numpy as np, networkx as nx
    import bpp_graphs as BG
    import stabiliser_code as sc, tableau as ta
    sys.setrecursionlimit(10000)
    g = BG.graph(nq)
    adj = nx.to_numpy_array(g, nodelist=range(nq), dtype=np.uint16)
    _, _, T = sc.create_graph_code(adj, code_node=0)
    T = np.asarray(ta.to_gf2_tableau(T), dtype=np.uint8)
    n = T.shape[1] // 2
    inst = Instance(T, n, loss)
    out = dict(nq=nq, loss=loss)
    for kind, depth, look in VARIANTS:
        t0 = time.perf_counter()
        try:
            v, lb = inst.run(kind, depth, look)
            out[f"{kind}{depth}-f{look}"] = dict(p_succ=v, bound=lb, seconds=time.perf_counter() - t0)
        except MemoryError as e:
            out[f"{kind}{depth}-f{look}"] = dict(error=repr(e))
            inst.fcache.clear()
    return out


if __name__ == "__main__":
    fn = sys.argv[1]
    nqs = list(map(int, sys.argv[2:])) or list(range(5, 12))
    res = json.load(open(fn)) if os.path.exists(fn) else []
    have = {(r["nq"], r["loss"]) for r in res}
    cells = [(nq, l) for nq in nqs for l in LOSSES if (nq, l) not in have]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 3)), max_tasks_per_child=1) as ex:
        futs = [ex.submit(job, *c) for c in cells]
        for c, f in zip(cells, futs):
            try:
                r = f.result()
            except Exception as e:
                r = dict(nq=c[0], loss=c[1], error=repr(e))
            res = [x for x in res if (x["nq"], x["loss"]) != c] + [r]
            json.dump(sorted(res, key=lambda x: (x["nq"], x["loss"])), open(fn, "w"), indent=1)
            print(c, {k: (round(v["p_succ"], 5), round(v["seconds"], 1)) if isinstance(v, dict) and "p_succ" in v else v
                      for k, v in r.items() if k not in ("nq", "loss")}, flush=True)
