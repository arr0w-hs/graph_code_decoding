import itertools, numpy as np
from gcd.unheralded import study as ST
from gcd.unheralded import core as U
for code in ("hexagonal(3,3)", "square(3,3)", "surface d=3"):
    T = ST.small_codes()[code]; n = T.shape[1] // 2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n - 1)
    others = [q for q in range(n) if q != n - 1]
    for p in (0.1, 0.3):
        line = f"{code:15s}{p}"
        for trust in (False, True):
            v, _ = U.exact_optimum(tab, p, trust_output=trust, exact_done=True)
            h = 0.0
            for bits in itertools.product([0, 1], repeat=len(others)):
                L = np.zeros(n, bool); L[others] = np.array(bits, bool); k = sum(bits)
                h += U.heralded_success(tab, L, trust_output=trust) * p ** k * (1 - p) ** (len(others) - k)
            line += f"   {'trusted' if trust else 'strict '}: U {h:.4f} V* {v:.4f} gap {h - v:.4f}"
        print(line, flush=True)
