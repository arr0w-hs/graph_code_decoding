"""Access to BPP's decoder package LTdecode (unmodified clone in external/LTdecode).

LTdecode imports `alcpack`, an unpublished dependency of which it uses only
`local_complementation`; this module provides that function under the name
`alcpack` and puts LTdecode on the path. Set LTDECODE_PATH to use another clone.

    from gcd.fusion.ltdecode import logical_fusions as LF
"""
import itertools
import os
import sys
import types

from gcd.paths import WORKSPACE

LTDECODE = os.environ.get("LTDECODE_PATH", str(WORKSPACE / "external" / "LTdecode"))


def local_complementation(g, v):
    g = g.copy()
    nb = list(g.neighbors(v))
    for a, b in itertools.combinations(nb, 2):
        if g.has_edge(a, b):
            g.remove_edge(a, b)
        else:
            g.add_edge(a, b)
    return g


if "alcpack" not in sys.modules:
    _alc = types.ModuleType("alcpack", "Stand-in for LTdecode's unpublished alcpack dependency.")
    _alc.local_complementation = local_complementation
    sys.modules["alcpack"] = _alc
if LTDECODE not in sys.path:
    sys.path.insert(0, LTDECODE)

import logical_fusions  # noqa: E402
