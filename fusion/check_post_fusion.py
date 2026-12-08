"""Compare BPP's post-fusion Pauli phase with the exact single-code optimum.

Leaf class: the first fusion attempt (at their first chosen output t) succeeds,
no losses or failures before it. Their per-code success pp(eta) is read from the
ACF results dict; ours is exact_optimum on the code with target qubit t and a
trusted (fused) output.
"""
import os, sys, resource
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../external/LTdecode"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, networkx as nx
import logical_fusions as LF
import bpp_graphs as BG
import stabiliser_code as sc, tableau as ta, unheralded as U

os.nice(15)
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
for nq in map(int, sys.argv[1:] or range(5, 11)):
    g = BG.graph(nq)
    dicts = LF.get_fusion_performance(g, decoder_type="ACF")
    keys = [k for k in dicts["fusion"] if len(k[0]) == 1 and not any(k[1:])]
    (key,) = keys
    t = key[0][0]
    adj = nx.to_numpy_array(g, nodelist=range(nq), dtype=np.uint16)
    _, _, T = sc.create_graph_code(adj, code_node=0)
    T = np.asarray(ta.to_gf2_tableau(T), dtype=np.uint8)
    n = T.shape[1] // 2
    assert n == nq - 1
    full = U.OperatorTable.enumerate_all(T, 3, target_qubit=t - 1)
    sel = full.anti.sum(axis=1) == 1                 # SPC: anticommute only on the output
    tab = U.OperatorTable(full.xs[sel], full.zs[sel], n, 3, t - 1)
    line = [f"nq={nq} out={t}"]
    for eps in (0.01, 0.05, 0.1, 0.2):
        eta = 1 - eps
        pp = sum(eta ** (c['x'] + c['y'] + c['z']) * (1 - eta) ** (c['xf'] + c['yf'] + c['zf']) for c in dicts["fusion"][key])
        opt = U.exact_optimum(tab, eps, trust_output=True)[0]
        line.append(f"eps={eps}: BPP {pp:.7f} opt {opt:.7f}")
    print(" | ".join(line), flush=True)
