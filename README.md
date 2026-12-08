# graph_code_decoding

Loss-tolerant measurements and fusions on graph codes.

## Layout

| path | contents |
|---|---|
| `*.py` (top level) | shared modules: `tableau`, `stabiliser_code`, `generalised_spf`, `decoder_methods`, `spf_graphs`, `code_importer`, threshold and plotting scripts |
| `gcd/sampling/` | searching short logical operators: ISD, Canteaut–Chabaud, operator pools, QDistRnd bridge, distance lower bounds |
| `gcd/unheralded/` | measurement policies under unheralded loss: `core` (operator tables, exact optimum, union bounds, policies, simulation), rollout study, `values/` (V_dc, V_fam, ...) |
| `gcd/fusion/` | adaptive logical fusion in the setting of Bell, Pettersson & Paesani: exact solvers, heuristic policies, pairing, multi-logical codes, LTdecode access |
| `scripts/` | experiment drivers and analysis (`scripts/unheralded/experiments/<study>/`, `scripts/fusion/`) |
| `tests/` | regression tests (`pytest -q`) |
| `notebooks/` | worked examples and playgrounds |
| `notes/` | write-ups: `latex/` sources (build with `latexmk -pdf NAME.tex` there) and `pdf/` |
| `results/` | `fusion/` (tracked JSON), `value_rollout/` (local, not tracked) |

External code is expected next to the repository: `../external/LTdecode`
(override with `LTDECODE_PATH`) and `../QDistRnd`.

## Setup

    pip install -e . --no-deps      # makes gcd and the shared top-level modules importable
    pytest -q                       # from the repository root

Solvers with a command line run as modules, e.g.

    python -m gcd.fusion.optimal results/fusion/bpp_optimal.json 5 6 7
    python scripts/fusion/bpp_baseline.py results/fusion/bpp_baseline.json 5
