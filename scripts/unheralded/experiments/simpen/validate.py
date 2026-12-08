import itertools, numpy as np
from gcd.unheralded import study as ST
from gcd.unheralded import core as U
from gcd.unheralded.values import simpen

class Base(U._BasePolicy):
    """Same rule as the simulator, through run_trial."""
    name = "base"
    def __init__(self, tab, sp):
        super().__init__(tab); self.sp = sp
    def stop(self, measured, dead_mask, live, p):
        return True
    def choose(self, measured, dead_mask, live, p):
        sp = self.sp; clear = sp._clear(measured, dead_mask)
        rem = sp.need0 & ~clear
        key = np.where(live, U.popcount(rem)*64 + U.popcount(sp.req0 & ~clear), 1<<40)
        i = int(np.argmin(key)); nd = int(rem[i])
        q = (nd & -nd).bit_length()-1
        return q, int(self.table.basis[i, q])

for code in ("surface d=3", "hexagonal(3,3)", "crazy(2,4)"):
    T = ST.small_codes()[code]; n = T.shape[1]//2
    tab = U.OperatorTable.enumerate_all(T, ST.G, target_qubit=n-1)
    for p in (0.1, 0.3):
        sp = simpen.SimPenaltyPolicy(tab, M=8000, N=8000)
        live = np.ones(len(tab), bool)
        L = sp._samples(p)
        est = sp._base_success(live, np.int64(0), L).mean()
        B = Base(tab, sp); others=[q for q in range(n) if q!=n-1]; tot=0
        for bits in itertools.product([0,1], repeat=len(others)):
            Lv=np.zeros(n,bool); Lv[others]=np.array(bits,bool); k=sum(bits)
            tot += p**k*(1-p)**(len(others)-k)*U.run_trial(tab,B,Lv,p,trust_output=False)["success"]
        print(f"{code:15s}{p} table {len(tab)}  sim {est:.4f}  exact base {tot:.4f}  (se {np.sqrt(est*(1-est)/8000):.4f})", flush=True)
