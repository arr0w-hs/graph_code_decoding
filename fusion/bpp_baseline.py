"""Step 1: reproduce the adaptive logical-fusion curves of BPP Fig. 9(b) with LTdecode.

Builds LTdecode's adaptive fusion decision trees ('AW': random failure basis with
weight w, 'ACF': heuristically chosen failure basis) for the SPC-subthreshold graphs
and stores the success / XX / ZZ probabilities on a loss grid.
Usage: [FAMILY=SPC_SUBTHRESH|SPC_BREAKEVEN|PAULI_SUBTHRESH] bpp_baseline.py OUT.json [nq ...]
"""
import json, os, sys, time, resource
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../external/LTdecode"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import logical_fusions as LF
import bpp_graphs as BG
FAMILY = os.environ.get('FAMILY', 'SPC_SUBTHRESH')
graph = lambda nq: BG.graph(nq, getattr(BG, FAMILY))

LOSSES = [0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.2, 0.25, 0.3]


def run(nq, pfail=0.5):
    out = {}
    for kind in ("AW", "ACF"):
        t0 = time.perf_counter()
        dicts = LF.get_fusion_performance(graph(nq), decoder_type=kind)
        tb = time.perf_counter() - t0
        rows = []
        for eps in LOSSES:
            if kind == "AW":
                dec = LF.AdaptiveFusionDecoder(LF.gen_ring_graph(3))
                dec.results_dicts = dicts
                pr = dec.get_probs_from_outcomes(1 - eps, pfail, 0.5)
            else:
                pr = LF.prob_from_dict(1 - eps, pfail, dicts, decoder_type="ACF")
            rows.append(dict(loss=eps, **{k: float(v) for k, v in pr.items()}))
        out[kind] = dict(build_seconds=tb, rows=rows)
        print(nq, kind, f"{tb:.1f}s", " ".join(f"{r['loss']}:{r['fusion']:.4f}" for r in rows), flush=True)
    return out


if __name__ == "__main__":
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    fn = sys.argv[1]
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    for nq in map(int, sys.argv[2:] or range(5, 11)):
        if str(nq) in res:
            continue
        res[str(nq)] = run(nq)
        json.dump(res, open(fn, "w"), indent=1)
