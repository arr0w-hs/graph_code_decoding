"""Sampling g-SPF logical pairs with the GAP package QDistRnd.

The sampler itself lives in the QDistRnd fork, `lib/logical_sampling.g`
(branch `logical_sampling`): `SampleSPFPairs` row-reduces the stabilizer under
a random qubit order, reduces both logicals against it with the same
information set, repairs pairs that violate the g-condition and polishes the
valid ones -- the same algorithm as `isd.isd_search`, with the linear algebra
done by GAP's compiled GF(2) kernel.

This module is the Python side:

  GapSession            one persistent GAP process per Python process; data
                        goes through temporary files
  sample_pairs          the sampler on an already reduced problem
  gap_shortest_logical  drop-in for `isd.isd_shortest_logical`
  gap_build_pool        drop-in for `canteaut_chabaud.build_pool_cc`
  gap_residual_pool     drop-in for `unheralded.residual_pool`

Layouts: this repo stores a Pauli on n qubits as [X_1..X_n | Z_1..Z_n];
QDistRnd intercalates them as (X_1, Z_1, X_2, Z_2, ...). Qubit indices are
0-based here and 1-based in GAP. Both conversions happen only in this module.
"""

import atexit
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import tableau as ta
import stabiliser_code as sc
from gcd.paths import WORKSPACE
from gcd.sampling.isd import reduce_problem, commuting_generators, support_and_anti, violation

GAP = os.environ.get("QDR_GAP", str(Path.home() / "miniconda3/envs/GSPF/bin/gap"))
SAMPLER = os.environ.get(
    "QDR_SAMPLER",
    str(WORKSPACE / "QDistRnd" / "lib" / "logical_sampling.g"))

_END = "__QDR_END__"


class GapError(RuntimeError):
    pass


class GapSession:
    """A persistent GAP process with the sampler loaded.

    GAP starts in about 0.6 s, so a session is kept open and reused; each
    Python process gets its own (`session()`), which keeps worker pools safe.
    """

    def __init__(self, gap=GAP, sampler=SAMPLER):
        self.dir = tempfile.mkdtemp(prefix="qdr_")
        self.proc = subprocess.Popen(
            [gap, "-q", "-A", "-b", "--quitonbreak", "-o", "4g"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1)
        self.calls = 0
        self.run(f'Read("{sampler}");')

    def run(self, code):
        """Execute GAP code; returns what it printed. Raises GapError if GAP
        stops (an error ends the session, because of --quitonbreak)."""
        if self.proc.poll() is not None:
            raise GapError("GAP session has exited")
        self.proc.stdin.write(code + f'\nPrint("{_END}\\n");\n')
        self.proc.stdin.flush()
        out = []
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise GapError("GAP exited:\n" + "".join(out[-30:]))
            if line.strip() == _END:
                return "".join(out)
            out.append(line)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT;\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


_SESSION = {}


def session():
    """This process's GAP session, started on first use."""
    pid = os.getpid()
    s = _SESSION.get(pid)
    if s is None or s.proc.poll() is not None:
        s = GapSession()
        _SESSION[pid] = s
        atexit.register(s.close)
    return s


# --------------------------------------------------------------------------
# layout conversion
# --------------------------------------------------------------------------
def _intercalate(V):
    """[X | Z] rows -> (X1, Z1, X2, Z2, ...) rows."""
    V = np.atleast_2d(np.asarray(V, dtype=np.uint8))
    m = V.shape[1] // 2
    out = np.empty_like(V)
    out[:, 0::2] = V[:, :m]
    out[:, 1::2] = V[:, m:]
    return out


def _gap_matrix(V):
    if V.shape[0] == 0:
        return "[]"
    rows = ",".join("[" + ",".join(map(str, r)) + "]" for r in V)
    return f"[{rows}]*Z(2)^0"


def _gap_vector(v):
    return "[" + ",".join(map(str, v)) + "]*Z(2)^0"


# --------------------------------------------------------------------------
# the sampler on a reduced problem
# --------------------------------------------------------------------------
def sample_pairs(rows, x0, z0, g, num, target=None, avoid=(), keep=(), repair=True,
                 polish=True, maxrepair=24, maxsweeps=32, maxsupport=None, seed=None):
    """Run `SampleSPFPairs` in GAP.

    rows      (r, 2m) uint8, stabilizer generators (or the commuting subgroup
              when measurements were made), [X | Z] layout
    x0, z0    (2m,) representatives of the two logical classes
    target    0-based qubit that must lie in the anticommutation set, or None
    avoid     qubits placed first in the elimination order (the pair tends to
              vanish there); keep: placed last (its support tends to stay)

    Returns (xs, zs, stats): distinct valid pairs as (K, 2m) arrays in [X | Z]
    layout, and the sampler's counters.
    """
    S = session()
    rows = np.atleast_2d(np.asarray(rows, dtype=np.uint8)).reshape(-1, len(x0))
    x0 = np.asarray(x0, dtype=np.uint8).ravel()
    z0 = np.asarray(z0, dtype=np.uint8).ravel()
    m = x0.size // 2
    S.calls += 1
    inp = os.path.join(S.dir, "in.g")
    out = os.path.join(S.dir, "out.txt")
    opts = [f"target := {0 if target is None else int(target) + 1}",
            f"avoid := {[int(q) + 1 for q in avoid]}",
            f"keep := {[int(q) + 1 for q in keep]}",
            f"repair := {'true' if repair else 'false'}",
            f"polish := {'true' if polish else 'false'}",
            f"maxrepair := {int(maxrepair)}", f"maxsweeps := {int(maxsweeps)}"]
    if maxsupport is not None:
        opts.append(f"maxsupport := {int(maxsupport)}")
    if seed is not None:
        opts.append(f"seed := {int(seed)}")
    with open(inp, "w") as f:
        f.write(f"QDR_S := {_gap_matrix(_intercalate(rows))};\n")
        f.write("if Length(QDR_S) > 0 then ConvertToMatrixRep(QDR_S, 2); fi;\n")
        f.write(f"QDR_x0 := {_gap_vector(_intercalate(x0)[0])}; ConvertToVectorRep(QDR_x0, 2);\n")
        f.write(f"QDR_z0 := {_gap_vector(_intercalate(z0)[0])}; ConvertToVectorRep(QDR_z0, 2);\n")
        f.write(f"QDR_R := SampleSPFPairs(QDR_S, QDR_x0, QDR_z0, {int(g)}, {int(num)}, "
                f"rec({', '.join(opts)}));\n")
        f.write(f'WriteSPFPairs("{out}", QDR_R);\n')
    S.run(f'Read("{inp}");')

    with open(out) as f:
        head = f.readline().split()
        stats = {head[i]: int(head[i + 1]) for i in range(1, len(head) - 1, 2)}
        lines = [ln.split() for ln in f if ln.strip()]
    xs = np.zeros((len(lines), 2 * m), dtype=np.uint8)
    zs = np.zeros((len(lines), 2 * m), dtype=np.uint8)
    for i, (xa, xb, za, zb) in enumerate(lines):
        xs[i, :m] = np.frombuffer(xa.encode(), np.uint8) - 48
        xs[i, m:] = np.frombuffer(xb.encode(), np.uint8) - 48
        zs[i, :m] = np.frombuffer(za.encode(), np.uint8) - 48
        zs[i, m:] = np.frombuffer(zb.encode(), np.uint8) - 48
    return xs, zs, stats


# --------------------------------------------------------------------------
# drop-in replacements for the Python searches
# --------------------------------------------------------------------------
def _target_reduced(indices, target_qubit):
    if target_qubit is None:
        return None
    hit = np.nonzero(np.asarray(indices) == target_qubit)[0]
    return None if hit.size == 0 else int(hit[0])


def _lift(V, indices, n):
    """Reduced [X | Z] rows -> full width, zero on removed qubits."""
    V = np.atleast_2d(V)
    out = np.zeros((V.shape[0], 2 * n), dtype=np.uint8)
    m = len(indices)
    out[:, indices] = V[:, :m]
    out[:, np.asarray(indices) + n] = V[:, m:]
    return out


def gap_shortest_logical(tableau, lost_qubits, g, target_qubit=None, num=400,
                         seed=None, logical_qubit=0, **kw):
    """Shortest pair found by the GAP sampler, in the shape `isd_shortest_logical`
    returns (no measurements; use `gap_residual_pool` with a seed for those)."""
    T = ta.to_gf2_tableau(tableau)
    n = T.shape[1] // 2
    red = reduce_problem(T, lost_qubits, logical_qubit=logical_qubit)
    if red is None:
        return {"success": False, "status_name": "no clean logical", "x": None,
                "z": None, "support_size": None}
    T_red, x_red, z_red, indices = red
    tgt = _target_reduced(indices, target_qubit)
    if target_qubit is not None and tgt is None:
        return {"success": False, "status_name": "target lost", "x": None,
                "z": None, "support_size": None}
    xs, zs, st = sample_pairs(T_red, x_red, z_red, g, num, target=tgt, seed=seed, **kw)
    if len(xs) == 0:
        return {"success": False, "status_name": "no feasible pair found", "x": None,
                "z": None, "support_size": None, **st}
    s = support_and_anti(xs, zs, len(indices))[0]
    i = int(np.argmin(s))
    return {"success": True, "status_name": "gap", "support_size": int(s[i]),
            "x": _lift(xs[i], indices, n)[0], "z": _lift(zs[i], indices, n)[0], **st}


def gap_build_pool(tableau, g, target_qubit=None, num=2000, seed=None,
                   logical_qubit=0, **kw):
    """A `pool_estimate.Pool` of distinct pairs on the intact code, as
    `build_pool_cc` returns; feed it to `OperatorTable.from_pool`."""
    from gcd.sampling.pool_estimate import Pool
    T = ta.to_gf2_tableau(tableau)
    T2, xl, zl = sc.initialise_logical_basis(T, logical_qubit=logical_qubit)
    T2 = np.asarray(T2, dtype=np.uint8)
    n = T2.shape[1] // 2
    x0 = np.asarray(ta.to_gf2_tableau(xl)).ravel().astype(np.uint8)
    z0 = np.asarray(ta.to_gf2_tableau(zl)).ravel().astype(np.uint8)
    xs, zs, _ = sample_pairs(T2, x0, z0, g, num, target=target_qubit, seed=seed, **kw)
    pool = Pool(n=n)
    for x, z in zip(xs, zs):
        pool.add_pair(x, z)
    pool.sort()
    return pool


def gap_residual_pool(tableau, g, seed_x, seed_z, measured, dead, n,
                      target_qubit=None, num=100, seed=None, logical_qubit=0, **kw):
    """Same contract as `unheralded.residual_pool`: pairs on the code that is
    left -- lost qubits removed, measurements imposed -- seeded from an operator
    that is already valid there. Returns (xs, zs) in full coordinates."""
    from gcd.unheralded.measurement_sequence import single_qubit_measurement
    empty = (np.zeros((0, 2 * n), np.uint8), np.zeros((0, 2 * n), np.uint8))
    red = reduce_problem(tableau, list(dead), logical_qubit=logical_qubit)
    if red is None:
        return empty
    T_red, _x, _z, indices = red
    keepcols = np.concatenate([indices, np.asarray(indices) + n])
    tgt = _target_reduced(indices, target_qubit)
    if target_qubit is not None and tgt is None:
        return empty
    rows = T_red
    if measured:
        meas = [np.asarray(single_qubit_measurement((P & 1, P >> 1), q, n),
                           dtype=np.uint8)[keepcols] for q, P in measured.items()]
        rows = commuting_generators(T_red, meas)
    xs, zs, _ = sample_pairs(rows, np.asarray(seed_x, np.uint8).ravel()[keepcols],
                             np.asarray(seed_z, np.uint8).ravel()[keepcols], g, num,
                             target=tgt, seed=seed, **kw)
    if len(xs) == 0:
        return empty
    return _lift(xs, indices, n), _lift(zs, indices, n)
