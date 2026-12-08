"""V_chain at the root of each large-code pool, next to V_A / V_dc / T V_dc. Usage: chainroot.py DECOMP_DIR [workers]"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def job(code):
    os.nice(15)
    cap = 4 << 30
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    import stabiliser_code as sc
    from gcd.unheralded import study as ST
    from gcd.unheralded.values import vchain
    tab = ST._load_table(code, 3)
    T = ST.large_codes()[code]
    n = T.shape[1] // 2
    gens = np.asarray(sc.initialise_logical_basis(T, logical_qubit=0)[0], np.uint8) % 2
    stabs = vchain.low_weight_stabs(gens, n)
    out = {}
    for p in (0.1, 0.2, 0.3):
        t0 = time.perf_counter()
        F, v = vchain.build(tab, stabs, gens, None, p)
        out[str(p)] = dict(Vchain=v, slots=F.size, blocks=[len(b[0]) for b in F.blocks],
                           frame=len(F.frame), seconds=time.perf_counter() - t0)
    return code, out


if __name__ == "__main__":
    from gcd.unheralded import study as ST
    d = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        for f in as_completed([ex.submit(job, c) for c in sorted(ST.large_codes())]):
            code, out = f.result()
            fn = f"{d}/large_{code.replace(' ', '_')}.json"
            r = json.load(open(fn))
            for p, v in out.items():
                r["best"][p].update(Vchain=v["Vchain"], chain=v)
            json.dump(r, open(fn, "w"))
            for p, b in r["best"].items():
                c = out[p]
                print(f"{code:16s} p={p} Vchain={c['Vchain']:.4f} VA={b['VA']:.4f} Vdc={b['Vdc']:.4f} "
                      f"TVdc={b['TVdc']:.4f} lpx={b['lpx']:.4f} slots={c['slots']} blocks={c['blocks']} "
                      f"frame={c['frame']} ({c['seconds']:.0f}s)", flush=True)
