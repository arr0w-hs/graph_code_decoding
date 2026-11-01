import time
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from galois import GF2
import tableau as ta
from generalised_spf import generalised_spf_logical, gspf_ilp ,generalised_spf_logical_heuristic,update_T_and_logi_after_loss
import stabiliser_code as sc
from galois import GF2
from multiprocessing import Pool, cpu_count
from joblib import Parallel, delayed
from collections import defaultdict
plt.rcParams.update({'font.size': 14})


def run_p(args):
    p, stabi, xlogi, zlogi, previous_meas, numq, gg, num_shots = args

    success = 0

    for _ in range(num_shots):
        # lq = sample_lost_nodes(g, p)
        # lq = [node - 1 for node in lq]
        # lost_qubits = [0] * (2 * numq)
        # for c in lost_cols:
        #     lost_qubits[c] = 1
        #     lost_qubits[c + numq] = 1


        rng = random.Random()
        # lq =  [node for node in range(numq) if rng.random() < p and node != numq-1]
        lq =  [node for node in range(numq) if rng.random() < p]



        res = generalised_spf_logical(
            stabi,
            previous_meas,
            lq,
            gg,
            target_qubit=None,
            minimise_support=False
        )

        # res = generalised_spf_logical_heuristic(
        #     stabi,
        #     lq,
        #     target_qubit=None,
        # )


        # res = generalised_spf_logical_heuristic(
        #     stabi,
        #     lq,
        #     target_qubit=numq - 1,
        # )

        success += res["success"]

    return success / num_shots



def sample_lost_masks(num_qubits, p, num_shots = 1, exclude=None, rng=None):

    rng = np.random.default_rng(rng)

    # independent Bernoulli(p) loss per qubit
    lost_masks = rng.random(size = (num_shots, num_qubits)) < p

    if exclude is not None:
        lost_masks[:, exclude] = False

    # lost_qubits = np.flatnonzero(lost_masks)

    return lost_masks


def tele_rate_plot(gg, num_shots, save=False):

    lost_prob = np.linspace(0,1,21)
    for i in [3,5,7]:
        # cha = "hexagonal"
        # cha = "crazy graph"
        # g = hexagonal_lattice(i,i)
        # g = crazy_graph(i,i)
        # g = nx.to_numpy_array(g, dtype = np.uint16)
        # xlogi, zlogi, stabi = create_graph_code(g)

        # _,_,H,xlogi, zlogi = rotated_surface_code(i)
        _,_,H,xlogi, zlogi = surface_code(i)
        stabi = GF2(H)
        _,_,logicals = sc.find_logical_op_basis(stabi, i)
        xlogi=ta.to_gf2_tableau(logicals[0])
        zlogi=ta.to_gf2_tableau(logicals[1])

        numq=stabi.shape[1]//2
        print(numq)
        previous_meas = []

        fail_list = []
        fit = []
        args = [
            (p, stabi, xlogi, zlogi,
                previous_meas, numq, gg, num_shots)
            for p in lost_prob
        ]

        # i cannot import surface code but here is how you implement this with the functin abive
        #args=[(T,p,None,gg) for p in lost_prob] #not sure if this works
        #fail_list,_=Parallel(n_jobs=-1)(
            #delayed(compute_teleportation_rate)(arg) for arg in args
        #) #can we make them communicate somehow?

        fail_list = Parallel(n_jobs=-1)(
            delayed(run_p)(arg) for arg in args
        ) #can we make them communicate somehow?

        fail_list = np.asarray(fail_list)
        yerr = np.sqrt(fail_list * (1 - fail_list) / num_shots)

        # plt.title(f"Threshold plot for {cha} channel")
        plt.title(f"Threshold plot for surface code")
        plt.errorbar(
            lost_prob,
            fail_list,
            yerr=yerr,
            fmt="o-",
            label=f"Code is of distance {i}"
        )

    plt.xlabel("Loss Rate")
    plt.ylabel("Rate of teleportation")
    plt.grid()
    plt.legend()

    if save:
        plt.savefig(f"plots/surfacecode_threshold_g{gg}_{num_shots}"+".pdf", dpi=800, format="pdf", bbox_inches = 'tight')
    plt.show()

    return

def compute_erasure_rate(T, p, num_shots=2000, logical_qubit=0, logicals=None, reduce=False):
    """
    Estimate the probability that one logical qubit survives i.i.d. erasure
    of each physical qubit with probability p, i.e. that both of its logical
    operators can be cleaned off the lost qubits.

    Parameters
    ----------
    T : np.ndarray
        Stabiliser tableau, shape (n_stab, 2n). Works for k >= 1.
    p : float
        Loss probability per qubit.
    num_shots : int
        Number of Monte-Carlo samples.
    logical_qubit : int
        Which logical qubit to check (index into the symplectic basis
        built by sc.initialise_logical_basis). Ignored if logicals is given.
    logicals : [xlogical, zlogical], optional
        Anticommuting logical pair to use instead of computing one.
    reduce : bool
        Passed through to update_T_and_logi_after_loss.

    Returns
    -------
    success_rate : float
    success_rate_sem : float
    """
    num_qubits = T.shape[1] // 2

    if logicals is None:
        T, xlogical, zlogical = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
        logicals = [xlogical, zlogical]

    lost_mask = sample_lost_masks(num_qubits, p, num_shots)

    success = 0
    for ele in range(num_shots):
        lq = [int(c) for c in np.flatnonzero(lost_mask[ele])]
        *_, ok = update_T_and_logi_after_loss(T, list(logicals), lq, reduce=reduce)
        if ok:
            success += 1

    success_rate = success / num_shots
    success_rate_sem = np.sqrt(success_rate * (1 - success_rate) / num_shots)
    return success_rate, success_rate_sem

def compute_erasure_rate_fast(T, p, num_shots=2000, logical_qubit=0, logicals=None):
    """
    Same quantity as compute_erasure_rate, via a single GF(2) rank test per shot.
    """
    T = np.asarray(T, dtype=np.uint8)
    num_qubits = T.shape[1] // 2

    if logicals is None:
        _, xlogical, zlogical = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
    else:
        xlogical, zlogical = logicals
    L = np.vstack([np.asarray(xlogical, dtype=np.uint8).ravel(),
                   np.asarray(zlogical, dtype=np.uint8).ravel()])

    lost_mask = sample_lost_masks(num_qubits, p, num_shots)

    success = 0
    for ele in range(num_shots):
        lost = np.flatnonzero(lost_mask[ele])
        if lost.size == 0:
            success += 1
            continue
        cols = np.concatenate([lost, lost + num_qubits])
        T_E = T[:, cols]
        if sc._rank_gf2(np.vstack([T_E, L[:, cols]])) == sc._rank_gf2(T_E):
            success += 1

    rate = success / num_shots
    sem = np.sqrt(rate * (1 - rate) / num_shots)
    return rate, sem

import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def compute_teleportation_rate_with_spf_cache(T, p, target_qubit=None, g=1,
                    max_cache_size=2000,
                    method="Hybrid",
                    sem_target=0.02,
                    max_shots=1000,
                    min_shots=100,
                    batch_size=50,
                    seed=None,
                    return_raw=False):
    """
    Shots are drawn in batches of batch_size until the standard error of the
    teleportation rate is <= sem_target (after at least min_shots), or until
    max_shots is reached. Set sem_target=None to always run max_shots.
    """
    if seed is not None:
        np.random.seed(seed)

    cache = []
    num_qubits = T.shape[1] // 2
    support_list = []
    rt_list = []
    hits = 0
    solves = 0
    success = 0
    shots = 0
    heuristic_hits = 0
    ilp_fallbacks = 0

    _, xlogical, zlogical = sc.initialise_logical_basis(T)
    logicals = [xlogical, zlogical]

    def run_heuristic(lq):
        return generalised_spf_logical_heuristic(T, lq, g, target_qubit=target_qubit,
                                                 logicals=logicals)

    def run_gspf(lq):
        return generalised_spf_logical(T, [], lq, g, target_qubit=target_qubit,
                                       minimise_support=False, logicals=logicals,
                                       stop_at_first_pair=True)

    def current_sem():
        r = success / shots
        return np.sqrt(r * (1 - r) / shots)

    while shots < max_shots:
        n_batch = min(batch_size, max_shots - shots)
        lost_mask = sample_lost_masks(num_qubits, p, n_batch, exclude=target_qubit)

        for ele in range(n_batch):
            shots += 1
            lq = np.flatnonzero(lost_mask[ele])
            lost_set = set(int(c) for c in lq)

            if any(lost_set.isdisjoint(supp) for supp in cache):
                hits += 1
                success += 1
                continue

            solves += 1
            t0 = time.time()

            if method == "Heuristic":
                res = run_heuristic(lq)
            elif method == "g-SPF":
                res = run_gspf(lq)
            elif method == "Hybrid":
                res = run_heuristic(lq)
                if res["success"]:
                    heuristic_hits += 1
                else:
                    ilp_fallbacks += 1
                    res = run_gspf(lq)
            elif method == "ILP":
                T_gf2 = GF2(T)
                _, _, basis = sc.find_logical_op_basis(T_gf2, num_qubits)
                xlogi = ta.to_gf2_tableau(basis[0])
                zlogi = ta.to_gf2_tableau(basis[1])
                res = gspf_ilp(T_gf2, xlogi, zlogi, [], lq, g,
                               target_qubit=target_qubit, minimise_support=False)
            else:
                raise ValueError(f"unknown method {method!r}")

            rt_list.append(time.time() - t0)

            if res["success"]:
                success += 1
                supp = sc.pair_support(res["x"], res["z"], target_qubit)
                if supp is not None:
                    support_list.append(len(supp))
                    if supp not in cache:
                        cache.append(supp)
                        if len(cache) > max_cache_size:
                            cache.pop(0)

        if sem_target is not None and shots >= min_shots and current_sem() <= sem_target:
            break

    if return_raw:
        return success, shots, rt_list, support_list, cache, heuristic_hits, ilp_fallbacks

    return _summarise(success, shots, rt_list, support_list, cache,
                      heuristic_hits, ilp_fallbacks, method)

def _summarise(success, num_shots, rt_list, support_list, cache,
               heuristic_hits, ilp_fallbacks, method):
    """Turn raw per-shot data into the usual summary tuple."""
    teleportation_rate = success / num_shots
    teleportation_rate_sem = np.sqrt(teleportation_rate * (1 - teleportation_rate) / num_shots)

    if len(rt_list) == 0:
        avg_rt, rt_sem = "Nan", "Nan"
    else:
        avg_rt = np.mean(rt_list)
        rt_sem = np.std(rt_list, ddof=1) / np.sqrt(len(rt_list)) if len(rt_list) > 1 else 0.0

    if len(support_list) == 0:
        avg_supp, supp_sem = "Nan", "Nan"
    else:
        avg_supp = np.mean(support_list)
        supp_sem = np.std(support_list, ddof=1) / np.sqrt(len(support_list)) if len(support_list) > 1 else 0.0

    if method == "Hybrid":
        solves = len(rt_list)
        print(f"[Hybrid] heuristic settled {heuristic_hits}/{solves} solves, "
              f"ILP fallback on {ilp_fallbacks}")

    return teleportation_rate, teleportation_rate_sem, cache, avg_rt, rt_sem, avg_supp, supp_sem


# --- parallel driver ---------------------------------------------------------

def _run_chunk(args):
    T, p, target_qubit, g, max_cache_size, method, sem_target, max_shots, min_shots, batch_size, seed = args
    return compute_teleportation_rate_with_spf_cache(
        T, p, target_qubit=target_qubit, g=g, max_cache_size=max_cache_size,
        method=method, sem_target=sem_target, max_shots=max_shots,
        min_shots=min_shots, batch_size=batch_size, seed=seed, return_raw=True)


def compute_teleportation_rate_parallel(T, p, target_qubit=None, g=1,
                                        max_cache_size=2000, method="Hybrid",
                                        sem_target=0.02, max_shots=1000, min_shots=100,
                                        batch_size=50, n_workers=None, seed=0):
    n_workers = n_workers or os.cpu_count()
    per_max = [max_shots // n_workers + (i < max_shots % n_workers) for i in range(n_workers)]
    per_min = max(1, min_shots // n_workers)
    worker_sem = None if sem_target is None else sem_target * np.sqrt(n_workers)
    jobs = [(T, p, target_qubit, g, max_cache_size, method,
             worker_sem, k, per_min, batch_size, seed + i)
            for i, k in enumerate(per_max) if k > 0]

    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        outs = list(ex.map(_run_chunk, jobs))

    success = sum(o[0] for o in outs)
    shots = sum(o[1] for o in outs)
    rt_list = [t for o in outs for t in o[2]]
    support_list = [s for o in outs for s in o[3]]
    cache = list({supp for o in outs for supp in o[4]})
    heuristic_hits = sum(o[5] for o in outs)
    ilp_fallbacks = sum(o[6] for o in outs)

    return _summarise(success, shots, rt_list, support_list, cache,
                      heuristic_hits, ilp_fallbacks, method)


if __name__ == "__main__":
    pass

##########################################################################################################################################
 
#     from pathlib import Path

#     plt.figure()
#     base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
#     data_directory = base_dir / "er_results" / f"{date_str}_er"
#     data_directory.mkdir(parents=True, exist_ok=True)
#     # tele_rate_plot(gg=1, num_shots=2000, save=True)

#     # # Example: [[34,4,10]] over GF(3^2), so q=9 and p=3
#     # # html = cs.fetch_codetables_qecc(n=9, k=1)

#     # # Hx, Hz, H = cs.extract_stabilizer_matrix(html, n=9)

#     # # print("Hx shape:", Hx.shape)
#     # # print("Hz shape:", Hz.shape)
#     # # print("H shape :", H.shape)
#     # # print("commutes:", cs.check_stabilizer_commutes(Hx, Hz))

#     # # H = GF2(H)

#     # # a = sc.d_logical_op_basis(H, 9, CSS=True)
#     # # print(a)

#     num_shots = 2
#     lost_prob = np.linspace(0,1,9)
#     for i in [3]:

#         fail_list = []
#         _,_,H,xlogi, zlogi = surface_code(i)
#         stabi = GF2(H)
#         _,_,logicals = sc.find_logical_op_basis(stabi, i)
#         xlogi=ta.to_gf2_tableau(logicals[0])
#         zlogi=ta.to_gf2_tableau(logicals[1])

#         for p in lost_prob:
#             out = compute_teleportation_rate(stabi, p, g=1, max_cache_size=num_shots, num_shots=num_shots)
#             print(out)

#             output_path = data_directory / f"{time_str}_{n}_output.csv"
#             with output_path.open("w", newline="", encoding="utf-8") as f:
#                 writer = csv.writer(f)
#                 writer.writerow(out_dict.keys())
#                 writer.writerows(zip(*out_dict.values()))
#     #         fail_list.append(t)


#     #     fail_list = np.asarray(fail_list)
#     #     yerr = np.sqrt(fail_list * (1 - fail_list) / num_shots)

#     #     # plt.title(f"Threshold plot for {cha} channel")
#     #     plt.title(f"Threshold plot for rotated-surface code")
#     #     plt.errorbar(
#     #         lost_prob,
#     #         fail_list,
#     #         yerr=yerr,
#     #         fmt="o-",
#     #         label=f"Code is {i}x{i}"
#     #     )

#     # plt.xlabel("Loss Rate")
#     # plt.ylabel("Rate of teleportation")

#     # plt.legend()
#     # plt.grid()
#     # # plt.savefig(f"plots/rotated_surfacecode_threshold_5_heu_g{gg}_{num_shots}"+".pdf", dpi=800, format="pdf", bbox_inches = 'tight')
#     # plt.show()
