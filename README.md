# Graph Code Decoding for generalised Stabiliser Path Findin (g-SPF)

A Python package for studying qubit loss in graph and stabiliser codes. It includes tools for constructing graph codes, working with Pauli operators in tableau form, and finding logical operators using generalised stabiliser pathfinding (g-SPF).

*AI acknowledgement*: this readme was generated using ChatGPT Astra 6.3 Light

## Installation

From the repository root (the directory containing `pyproject.toml`), create a virtual environment and install the package in editable mode. The commands below use Bash on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

With an editable installation, changes to Python files in `src/graph_code_decoding/` take effect the next time you start Python. For a standard installation, use `python -m pip install .` instead.

## Verify the installation

Run this command in the same environment to check the package location and load the decoder modules.

```bash
python -c "import graph_code_decoding as gcd; print(gcd.__file__); from graph_code_decoding import tableau, stabiliser_code, decoder_methods, generalised_spf; print('Imports successful')"
```

For an editable installation, the path should end in `src/graph_code_decoding/__init__.py`. The final message confirms that all four modules loaded.

## Core modules

| Module | Purpose |
| --- | --- |
| `stabiliser_code` | Construct graph codes and obtain logical operators and stabiliser generators |
| `code_importer` | Construct stabiliser codes (RSC, BB, standard SC) and obtain logical operators and stabiliser generators |
| `tableau` | Convert between tableau and Pauli representations and check commutation |
| `decoder_methods` | Provide shared routines for decoding |
| `generalised_spf` | Find logical representatives using generalised stabiliser pathfinding |

## Development

Keep reusable code in `src/graph_code_decoding/` and correctness tests in `tests/`. Run the following commands from the repository root to install the test dependencies and run the test suite.

```bash
python -m pip install -e ".[test]"
python -m pytest tests/
```

## Licence

Released under the [MIT Licence](LICENSE).