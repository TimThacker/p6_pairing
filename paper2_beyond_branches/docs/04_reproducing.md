# 04 · Reproducing the linear extension studies

Every study is one script in [`paper2_beyond_branches/scripts/`](../../paper2_beyond_branches/scripts/). Each writes into [`paper2_beyond_branches/results/`](../../paper2_beyond_branches/results/), and its docstring lists its options. Run from the repository root with `uv run python paper2_beyond_branches/scripts/<script>.py ...`. Times are on one desktop (16 threads, no numba). The original paper's studies are in [`paper1_linear_bounding_sets/study/`](../../paper1_linear_bounding_sets/study/) (see `CODE_MAP.md`); the AC studies are in [`../nonlinear/05_reproducing.md`](../../paper3_ac_screening/docs/05_reproducing.md).

## Parts A and B

| What | Command | Time | Output |
|---|---|---|---|
| Part A on every system | `a5_systems.py case1354pegase` | minutes | `a5_*.json` |
| Part B on a large system | `b5_systems.py case1354pegase` | minutes | `b5_*.json` |

The other single-system checks (`a1_check.py`, `a2_search.py`, `a4_energy.py`, `b1_check.py`–`b4_degen.py`) run in seconds to minutes; their docstrings say what each checks.

## Part E in DC: corrective SC-OPF (J2)

| What | Command | Time | Output |
|---|---|---|---|
| DC corrective SC-OPF over κ | `e1_scopf.py case118 1.0` | seconds to minutes (ACTIVSg2000: `step=5`, about 1 h) | `e1_*.json` |

## Tests

```bash
uv run pytest paper1_linear_bounding_sets/tests paper2_beyond_branches/tests          # J1 and the linear extensions: about 40 s
```
