"""Largest U - V* gaps on reached states of hexagonal(3,3), p=0.3: what structure causes them?"""
import itertools, numpy as np
from gcd.unheralded import study as ST
from gcd.unheralded import core as U
from gcd.unheralded.values import static

code, p = "hexagonal(3,3)", 0.3
T = ST.small_codes()[code]; n = T.shape[1] // 2
tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
_, policy, memo = U.exact_optimum(tab, p, trust_output=False, return_values=True, exact_done=True)
P = static.StaticPolicy(tab)
NAME = {0: "I", 1: "X", 2: "Z", 3: "Y"}


def exact_u(r, unt):
    m = U._minimal_sets(r) if r.size else r
    if not m.size:
        return 0.0, m
    k = len(unt); pats = np.arange(1 << k)
    Lb = np.zeros(1 << k, np.int64)
    for j, qq in enumerate(unt):
        Lb |= ((pats >> j) & 1).astype(np.int64) << qq
    nl = np.array([bin(x).count("1") for x in range(1 << k)])
    w = p ** nl * (1 - p) ** (k - nl)
    return float(w[((Lb[:, None] & m[None, :]) == 0).any(axis=1)].sum()), m


reach = {tuple([U.UNTOUCHED] * n): 1.0}; frontier = list(reach)
for _ in range(n):
    nxt = {}
    for st in frontier:
        a = policy.get(st)
        if a is None:
            continue
        q, Pb = a
        for s2, w in ((st[:q] + (U.MEAS[Pb],) + st[q + 1:], 1 - p), (st[:q] + (U.DEAD,) + st[q + 1:], p)):
            nxt[s2] = nxt.get(s2, 0.0) + reach[st] * w
    reach.update({s: reach.get(s, 0) + w for s, w in nxt.items()}); frontier = list(nxt)

res = []
for st in reach:
    if st not in policy:
        continue
    measured = {q: U.MEAS_BASIS[s] for q, s in enumerate(st) if s >= 2}
    dead = np.array([s == U.DEAD for s in st])
    live = tab.compatible(measured, dead); clear = P._clear(measured, dead)
    unt = [q for q in range(n) if st[q] == U.UNTOUCHED and q != tab.target]
    u, m = exact_u((P.req0 & ~clear)[live], unt)
    res.append((reach[st] * (u - memo[st]), u - memo[st], st, live, clear, unt, m))
res.sort(key=lambda x: -x[0])
for wg, gap, st, live, clear, unt, m in res[:4]:
    print(f"\nstate {''.join('.xXZY'[s] if s else '_' for s in st)}  reach-weighted gap {wg:.5f}  gap {gap:.4f}  untouched {unt}")
    print(f"  live {live.sum()}, minimal requirement sets {m.size}; optimal action {policy[st]}, pen {P.penalty(live, clear, p):.4f}")
    # minimal routes with their per-qubit Paulis on untouched qubits
    idx = np.flatnonzero(live)
    r = P.req0[idx] & ~clear
    shown = set()
    for i in idx[np.argsort(U.popcount(r))]:
        key = int(P.req0[i] & ~clear)
        if key in shown or key not in set(m.tolist()):
            continue
        shown.add(key)
        lab = " ".join(f"{q}:{'A' if tab.anti[i, q] else NAME[int(tab.basis[i, q])]}" for q in unt if (key >> q) & 1)
        print(f"    route  {lab}")
        if len(shown) >= 8:
            break
