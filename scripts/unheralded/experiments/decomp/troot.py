"""T V_dc at the root of each large-code pool, next to V_A from check.py. Usage: troot.py DECOMP_DIR [workers]"""
import json, os, sys, resource, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def job(code):
    os.nice(15)
    cap = min(4 << 30, resource.getrlimit(resource.RLIMIT_AS)[1] % (1 << 62) or 4 << 30)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    from gcd.unheralded import study as ST
    from gcd.unheralded.values import lookdc
    tab = ST._load_table(code, 3)
    P = lookdc.LookDcPolicy(tab, k=2, inner_top=10, cmax=10, top_actions=10, trust_output=False)
    live = np.ones(len(tab), bool)
    out = {}
    for p in (0.1, 0.2, 0.3):
        t0 = time.perf_counter()
        out[str(p)] = dict(TVdc=P._look(live, np.int64(0), p, 2, ())[0], seconds=time.perf_counter() - t0)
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
                r["best"][p]["TVdc"] = v["TVdc"]
            json.dump(r, open(fn, "w"))
            for p, b in r["best"].items():
                print(f"{code:16s} p={p} VA={b['VA']:.4f} Vdc={b['Vdc']:.4f} TVdc={b['TVdc']:.4f} lpx={b['lpx']:.4f} ({out[p]['seconds']:.0f}s)", flush=True)
