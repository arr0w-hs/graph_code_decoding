"""Regression tests: reference values recorded before the package restructuring
(December 2026), plus import and compile checks for every module and script.

Run from the repository root:  pytest -q
"""
import importlib
import pkgutil
import py_compile
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import stabiliser_code as sc
import tableau as ta
import gcd
from gcd.paths import REPO
from gcd.fusion import graphs as BG

TOL = 1e-9


def tableau_of(nq):
    adj = nx.to_numpy_array(BG.graph(nq), nodelist=range(nq), dtype=np.uint16)
    return np.asarray(ta.to_gf2_tableau(sc.create_graph_code(adj, code_node=0)[2]), dtype=np.uint8)


# ---------------------------------------------------------------- structure
def test_all_package_modules_import():
    # vdcfast/vdccont need numba; skip those if it is missing
    for m in pkgutil.walk_packages(gcd.__path__, "gcd."):
        if m.name == "gcd.fusion.ltdecode" and not (REPO.parent / "external" / "LTdecode").exists():
            continue
        try:
            importlib.import_module(m.name)
        except ModuleNotFoundError as e:
            if e.name in ("numba",):
                continue
            raise


def test_all_scripts_compile():
    for f in sorted((REPO / "scripts").rglob("*.py")):
        py_compile.compile(str(f), doraise=True)


# ---------------------------------------------------------------- fusion
@pytest.mark.parametrize("nq, value", [(5, 0.6998413668750001), (6, 0.722711598159375), (7, 0.7664353999046719)])
def test_fusion_optimum_in_bpp_protocol(nq, value):
    from gcd.fusion.optimal import solve
    T = tableau_of(nq)
    assert abs(solve(T, T.shape[1] // 2, 0.9)[0] - value) < TOL


def test_interleaving_gives_no_gain_on_pentagon():
    from gcd.fusion.interleaved import Solver
    S = Solver(tableau_of(5), 4, 0.1, allow_pauli=True)
    assert abs(S.W(*S.root()) - 0.6998413668750001) < TOL


def test_any_pairing_equals_matched_on_pentagon():
    from gcd.fusion.pairing import job
    r = job(5, 0.1)
    assert abs(r["any_pair"]["p_succ"] - 0.6998413668750001) < TOL
    assert abs(r["matched"]["p_succ"] - 0.6998413668750001) < TOL


def test_multi_logical_reduces_to_single_and_to_product():
    from gcd.fusion import multi_logical as ML
    pent = nx.to_numpy_array(BG.graph(5), nodelist=range(5), dtype=np.uint8)
    assert abs(ML.p_succ(pent, 1, 0.1)[0] - 0.6998413668750001) < TOL
    # two disjoint pentagons as one two-logical code: product of the single values
    V = 10
    order = [0, 5] + list(range(1, 5)) + list(range(6, 10))
    M = np.zeros((V, V), dtype=np.uint8)
    M[:5, :5] = pent
    M[5:, 5:] = pent
    M = M[np.ix_(order, order)]
    assert abs(ML.p_succ(M, 2, 0.1)[0] - 0.6998413668750001 ** 2) < 1e-6


def test_ltdecode_baseline_pentagon():
    if not (REPO.parent / "external" / "LTdecode").exists():
        pytest.skip("external/LTdecode not cloned")
    from gcd.fusion.ltdecode import logical_fusions as LF
    dicts = LF.get_fusion_performance(BG.graph(5), decoder_type="ACF")
    pr = LF.prob_from_dict(0.9, 0.5, dicts, decoder_type="ACF")
    assert abs(float(pr["fusion"]) - 0.699841366875) < 1e-9


# ---------------------------------------------------------------- unheralded
def test_operator_table_and_exact_optimum():
    from gcd.unheralded import core as U
    tab = U.OperatorTable.enumerate_all(tableau_of(6), 3, target_qubit=0)
    assert len(tab) == 92
    eo = U.exact_optimum(tab, 0.2)
    v = eo[0] if isinstance(eo, tuple) else eo
    assert abs(v - 0.9600000000000001) < TOL


def test_vdc_is_a_lower_bound():
    pytest.importorskip("numba")
    from gcd.unheralded import core as U
    from gcd.unheralded.values import vdcfast
    T = tableau_of(6)
    tab = U.OperatorTable.enumerate_all(T, 3, target_qubit=0)
    D = vdcfast.FastDcPolicy(tab)
    v = float(D.vdc(np.ones(len(tab), bool), np.int64(0), 0.2))
    assert abs(v - 0.6144000000000002) < TOL
    assert v <= 0.9600000000000001 + TOL


# ---------------------------------------------------------------- frames
def test_frames_merged_reproduces_optimum():
    from gcd.fusion import frames as FR
    T = tableau_of(6)
    S = FR.Solver(T, T.shape[1] // 2, 0.1, merge_frames=True)
    assert abs(S.root(joint=True) - 0.722711598159375) < TOL


def test_frames_matched_values():
    from gcd.fusion import frames as FR
    T = tableau_of(6)
    S = FR.Solver(T, T.shape[1] // 2, 0.1)
    assert abs(S.root(joint=True) - 0.722711598159375) < TOL      # no cost for nq=6
    tt = S.tg[2]
    assert abs(S.J(2, tt.all, 0, tt.all, 0) - 0.97653924) < 1e-8  # = V^2, checked by brute force
