import sys
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import threshold as ts
from code_importer import color_code, color_code_distance, color_code_sizes

plt.rcParams.update({'font.size': 12})
sys.path.append(os.path.dirname(__file__))
dr = os.path.dirname(__file__)
DATA_DIR = os.path.join(dr, "data", "color_code")


def roundoff(ele):
    """function to round off float"""
    ele = int(ele*100)/100
    if ele == 0.44:
        ele = 0.45
    return ele


def mer_edge(ele):
    """function to round off float"""
    g = nx.Graph()
    g.add_edges_from(ele)
    return g.number_of_edges()


# --- colour code threshold -----------------------------------------------------

def colour_code_threshold_results(ns=None, ps=np.linspace(0.05, 0.6, 15), g=1, method="Hybrid",
                                  sem_target=0.02, max_shots=1000, min_shots=100,
                                  save=True):
    """
    Run compute_teleportation_rate_parallel for triangular colour codes of
    sizes ns over loss probabilities ps. Results are saved per code size to
    data/color_code/n{n}_{method}.json, including the stopping parameters.

    Returns
    -------
    results : dict
        results[n] = (ps, rates, sems), ready for plot_colour_code_threshold.
    """
    if ns is None:
        ns = color_code_sizes(3)
    ps = np.asarray(ps, dtype=float)
    os.makedirs(DATA_DIR, exist_ok=True)

    results = {}
    for n in ns:
        n = int(n)
        _, _, T, _, _ = color_code(n)
        rates = np.zeros_like(ps)
        sems = np.zeros_like(ps)
        for i, p in enumerate(ps):
            rate, sem, *_ = ts.compute_teleportation_rate_parallel(
                T, p, g=g, method=method, sem_target=sem_target,
                max_shots=max_shots, min_shots=min_shots, seed=1000 * i)
            rates[i], sems[i] = rate, sem
            print(f"n={n:3d}  p={p:.3f}  rate={rate:.3f} ± {sem:.3f}")
        results[n] = (ps, rates, sems)

        if save:
            fname = os.path.join(DATA_DIR, f"n{n}_{method}.json")
            with open(fname, "w") as f:
                json.dump({
                    "n": n,
                    "d": int(color_code_distance(n)),
                    "g": g,
                    "method": method,
                    "sem_target": sem_target,
                    "max_shots": max_shots,
                    "min_shots": min_shots,
                    "ps": ps.tolist(),
                    "rates": rates.tolist(),
                    "sems": sems.tolist(),
                }, f, indent=2)
    return results


import glob

def load_colour_code_results(ns, method="Hybrid"):
    """
    Load saved results from data/color_code into the results dict.

    For each n, looks for every file n{n}_*.json (either naming convention).
    Files whose name contains `method` are preferred; if several remain, the
    most recently modified one is used.
    """
    results = {}
    for n in ns:
        n = int(n)
        files = glob.glob(os.path.join(DATA_DIR, f"n{n}_*.json"))
        if not files:
            raise FileNotFoundError(f"no results for n={n} in {DATA_DIR}")
        preferred = [f for f in files if method in os.path.basename(f)]
        pool = preferred or files
        path = max(pool, key=os.path.getmtime)
        with open(path) as f:
            dat = json.load(f)
        results[n] = (np.asarray(dat["ps"]), np.asarray(dat["rates"]), np.asarray(dat["sems"]))
        print(f"n={n:3d}: loaded {os.path.basename(path)}")
    return results


def plot_colour_code_threshold(results, p_th=None, ax=None, save=None):
    """
    Plot teleportation rate vs. loss probability for the triangular colour code,
    one curve per code size. results is the dict from colour_code_threshold_results.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    else:
        fig = ax.figure

    cmap = plt.get_cmap("viridis")
    sizes = sorted(results)
    for i, n in enumerate(sizes):
        ps, rates, sems = results[n]
        d = color_code_distance(n)
        ax.errorbar(ps, rates, yerr=sems,
                    marker="o", ms=4, capsize=2, lw=1.2,
                    color=cmap(i / max(len(sizes) - 1, 1)),
                    label=rf"$n={n}$, $d={d}$")

    if p_th is not None:
        ax.axvline(p_th, color="k", ls="--", lw=1, label=rf"$p_{{th}}\approx{p_th:.3f}$")

    ax.set_xlabel(r"loss probability $p$")
    ax.set_ylabel("localisation success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("6.6.6 colour code")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    if save is not None:
        fig.savefig(os.path.join(DATA_DIR, save), dpi=300, bbox_inches="tight")

    return fig, ax

# --- colour code erasure threshold -----------------------------------------------

def colour_code_erasure_results(ns=None, ps=np.linspace(0.05, 0.6, 15),
                                num_shots=2000, logical_qubit=0, reduce=False,
                                save=True):
    """
    Run compute_erasure_rate for triangular colour codes of sizes ns over loss
    probabilities ps. Results are saved per code size to
    data/color_code/erasure_n{n}_shots{num_shots}.json.

    Returns
    -------
    results : dict
        results[n] = (ps, rates, sems), ready for plot_colour_code_erasure.
    """
    if ns is None:
        ns = color_code_sizes(3)
    ps = np.asarray(ps, dtype=float)
    os.makedirs(DATA_DIR, exist_ok=True)

    results = {}
    for n in ns:
        n = int(n)
        _, _, T, _, _ = color_code(n)
        rates = np.zeros_like(ps)
        sems = np.zeros_like(ps)
        for i, p in enumerate(ps):
            rate, sem = ts.compute_erasure_rate_fast(T, p, num_shots=num_shots,
                                                logical_qubit=logical_qubit)
            rates[i], sems[i] = rate, sem
            print(f"[erasure] n={n:3d}  p={p:.3f}  rate={rate:.3f} ± {sem:.3f}")
        results[n] = (ps, rates, sems)

        if save:
            fname = os.path.join(DATA_DIR, f"erasure_n{n}_shots{num_shots}.json")
            with open(fname, "w") as f:
                json.dump({
                    "n": n,
                    "d": int(color_code_distance(n)),
                    "num_shots": num_shots,
                    "logical_qubit": logical_qubit,
                    "ps": ps.tolist(),
                    "rates": rates.tolist(),
                    "sems": sems.tolist(),
                }, f, indent=2)
    return results


def load_colour_code_erasure_results(ns, num_shots=2000):
    """Load previously saved erasure results from data/color_code."""
    results = {}
    for n in ns:
        n = int(n)
        with open(os.path.join(DATA_DIR, f"erasure_n{n}_shots{num_shots}.json")) as f:
            dat = json.load(f)
        results[n] = (np.asarray(dat["ps"]), np.asarray(dat["rates"]), np.asarray(dat["sems"]))
    return results


def plot_colour_code_erasure(results, p_th=None, ax=None, save=None):
    """
    Plot erasure success rate vs. loss probability for the triangular colour
    code, one curve per code size.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    else:
        fig = ax.figure

    cmap = plt.get_cmap("viridis")
    sizes = sorted(results)
    for i, n in enumerate(sizes):
        ps, rates, sems = results[n]
        d = color_code_distance(n)
        ax.errorbar(ps, rates, yerr=sems,
                    marker="o", ms=4, capsize=2, lw=1.2,
                    color=cmap(i / max(len(sizes) - 1, 1)),
                    label=rf"$n={n}$, $d={d}$")

    if p_th is not None:
        ax.axvline(p_th, color="k", ls="--", lw=1, label=rf"$p_{{th}}\approx{p_th:.3f}$")

    ax.set_xlabel(r"loss probability $p$")
    ax.set_ylabel("erasure decoding success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("6.6.6 colour code, erasure")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    if save is not None:
        fig.savefig(os.path.join(DATA_DIR, save), dpi=300, bbox_inches="tight")

    return fig, ax


if __name__ == "__main__":
    dstart=color_code_distance(127)
    ns = color_code_sizes(2,dstart)
    ps_erasure=np.linspace(0.3, 0.6, 15)
    ps=np.linspace(0.4,0.52,7)
    results_erasure = colour_code_erasure_results(ns,ps=ps_erasure)
    #results = load_colour_code_erasure_results(ns)
    plot_colour_code_erasure(results_erasure, save="colour_code_erasure.pdf")
    plt.show()

    results = colour_code_threshold_results(ns,ps=ps)
    # results = load_colour_code_results(ns)   # reuse saved data instead of recomputing
    plot_colour_code_threshold(results, save="colour_code_threshold.pdf")
    plt.show()

"""
    import cProfile, pstats

    _, _, T, _, _ = color_code(37)
    cProfile.run(
        "ts.compute_teleportation_rate_with_spf_cache(T, 0.3, num_shots=200)",
        "prof.out",
    )
    pstats.Stats("prof.out").sort_stats("cumulative").print_stats(20)"""