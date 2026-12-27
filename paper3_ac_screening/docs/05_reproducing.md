# 05 · Reproducing the nonlinear extension studies

Every study is one script in [`paper3_ac_screening/scripts/`](../../paper3_ac_screening/scripts/). Each writes into [`paper3_ac_screening/results/`](../../paper3_ac_screening/results/), and its docstring lists its options. Run from the repository root with `uv run python paper3_ac_screening/scripts/<script>.py ...`. Times are on one desktop (16 threads, no numba). The original paper's studies are in [`paper1_linear_bounding_sets/study/`](../../paper1_linear_bounding_sets/study/) (see `CODE_MAP.md`); the linear extension studies (Parts A, B, E in DC) are in [`../linear/04_reproducing.md`](../../paper2_beyond_branches/docs/04_reproducing.md).

## Part C (paper J3)

| What | Command | Time | Output |
|---|---|---|---|
| Part C on one system (C3, tiers, C4, rounding) | `c11_systems.py case1354pegase 1.0 n_rand=600 n_hard=200` | 10–60 min | `systems_*.json` |
| Rounding margin law | `c12_margin.py` | minutes | `margin_*.json` |

## Part D: AC N-1-1 with redispatch

| What | Command | Time | Output |
|---|---|---|---|
| Decide every first contingency | `d1_ac_adjust.py case118 1.0` | hours (ACTIVSg200: longer) | `d1_*.json` |
| Independent checks (pandapower re-solves) | `d2_verify.py ...` | minutes | `d2_*.json` |
| Witnesses of secure cases; minimax on undecided cases | `d4_secure_witness.py`, `d5_minimax.py` | hours | `d4_*`, `d5_*` |

## Part F: the AC-exact search

The brute-force references (`ac_ref_*.npz`, 55 MB) are not kept in the repository. Run the line that makes the one you need before the search that reads it.

| What | Command | Time | Output |
|---|---|---|---|
| Brute-force AC reference (fixed PV) | `f0_acref.py case_illinois200 1.0` (IEEE 118 uses `paper1_linear_bounding_sets/results/ac_loads_<lam>.npz`) | about 10 min | `ac_ref_<case>_<lam>.npz` |
| Search against brute force | `f1_acsearch.py 1.0`; `f1_acsearch.py 0.8 eps=0.1 theta_q=0.9`; `f1_acsearch.py 1.0 case=case_illinois200 boxes=element form=vdiff` | 6–11 min (IEEE 118), about 30 min (ACTIVSg200) | `f1_<case>_<lam>[...].json` |
| Brute-force reference with reactive limits | `f0q_acref.py 1.0` | about 4 min | `ac_ref_qlim_case118_<lam>.npz` |
| Brute-force reference over sections (H.11) | `f0_acref.py case118 1.0 zones=tapped`; `f0_acref.py case_illinois200 1.0 zones=tapped` | 2–4 min | `ac_ref_<case>_<lam>_zones.npz` |
| Search over sections against brute force (H.11) | `f1_acsearch.py 1.0 zones=tapped`; `f1_acsearch.py 1.0 case=case_illinois200 boxes=element form=vdiff zones=tapped` | about 4 min (IEEE 118), about 23 min (ACTIVSg200) | `f1_<case>_<lam>[...]_zones.json` |
| The search on the end-to-end pipeline, timed against brute force (H.12) | `OMP_NUM_THREADS=1 f1_acsearch.py 1.0 [zones=tapped] pipeline=direct brute=1`; `... case=case_illinois200 [zones=tapped] pipeline=direct brute=1`; `evaluation=proof` for proved evaluations | 3–6 min (IEEE 118), 6–12 min (ACTIVSg200) | `f1_<case>_<lam>_direct[_proof][_zones].json` |
| Thermal criteria in the search (H.13) | the H.12 commands with `thermal=1` (needs `brute=1`) | as H.12 | `f1_<case>_<lam>_direct[_zones]_thermal.json` |
| P1 / P6 events from a node-breaker layout (H.14) | `OMP_NUM_THREADS=1 uv run python paper3_ac_screening/scripts/h14_breakers.py <case> [thermal=1]` | IEEE 39, IEEE 118, ACTIVSg200 | `h14_breakers_<case>[_thermal].json` |
| Search with reactive limits (F.14) | `f1_acsearch.py 1.0 qlim=1` before F.15 (F.15's directional check is now always on) | about 23 min | `f1_case118_<lam>_qlim.json` |
| ... with F.15 (directional Q check, switched bases) | `f1_acsearch.py 1.0 qlim=1` (`qswitch=0` turns the switched bases off) | about 30 min | `f1_case118_<lam>_qlim_f15.json` |
| Coverage diagnostics | `g5_pairdiag.py`, `g7_panel.py`, `g8_slack.py` | minutes | `g5_*`, `g7_*`, `g8_*` |

## Part G: index, generality, reactive limits

| What | Command | Time | Output |
|---|---|---|---|
| Outage-indexed index and its relations | `g1_index.py`, `g1_relate.py`, `g3_grid.py` | minutes to an hour | `g1_*`, `g3_*` |
| Generality sweep (frozen screening test, seven cells) | `g6_soundness.py case39 form=vdiff` (`direct=1 dense=1` is the default; `dense=0` gives the F.13 test, `direct=0` the F.12 test) | seconds (small) to hours (PEGASE 1354: about 21 min per cell; ACTIVSg2000 with `n_pairs=1000 n_check=100`: about 22 min per cell). A MATPOWER file path is accepted as the case (`.../case_ACTIVSg2000.m`); `tag=<t>` writes `..._<t>.json` | `g6_soundness_<case>[_vdiff][_direct][_dense].json` |
| Sweep summary table | `g6_summary.py` | seconds | (prints) |
| How much reactive limits bind | `g9_qlim.py case118` | about 30 s per network | `g9_qlim_<case>.json` |
| Q-consistency check against Newton | `g10_qcheck.py case118` | about 40 s | `g10_qcheck_case118.json` |
| Invariance of `s_o` (Proposition G2) | `g11_invariance.py` | about 5 min | `g11_invariance_case118.json` |

## Part H: wall clock, the proof after the solve, breaker-to-breaker sections, end to end

| What | Command | Time | Output |
|---|---|---|---|
| Wall clock per phase against Newton and C3 (H.1, H.3) | `h1_wallclock.py case118` (`solvers=iter,ray,hybrid` adds the closed-form box, H.2); table: `h1_summary.py` | 1–2 min (small), about 15 min (PEGASE 1354, `n_el=40 n_pairs=300 n_newton=60`), about 1 h (ACTIVSg2000, `n_el=30 n_pairs=200 n_newton=40`) | `h1_wallclock_<case>.json` |
| Profile of the screening phases | `h0_profile.py case_illinois200` | about 15 s | (prints) |
| Sections: Kron equivalence, section-level screening against the sectioned network, the model-element view (H.4) | `h2_sections.py case39`; `h2_sections.py case118 n_sec=20 n_pairs=800` | under 2 min | `h2_sections_<case>.json` |
| End to end against brute force (H.9): Newton on every N-1 and N-1-1 contingency against setup + screening + Newton on the rest, one core, with the safety check | `h9_endtoend.py case118 pipes=direct` (`lam=0.8`, `lam=1.2`); `h9_endtoend.py case_illinois200 pipes=direct`; `h9_endtoend.py case1354pegase n_el=100 pipes=direct`; `pipes=` also takes `cheap`, `cheap+direct`, `cheap+scan+direct`; `zones=tapped` studies breaker-to-breaker sections (H.10) | about 3–4 min (IEEE 118, ACTIVSg200), about 6 min (PEGASE sample) | `h9_endtoend_<case>_<lam>.json` |
| The accuracy end of the test (H.17) | the same with `ap=profile:tight` (or one setting: `ap=whole_max:1e6`); `out=<path>` writes elsewhere | IEEE 118 about 1.3× the fast run; PEGASE about 10× per pair (run 40 elements: `n_el=40`) | `h9_endtoend_<case>_<lam>_h17_<variant>.json` |

## Tests

```bash
uv run pytest paper3_ac_screening/tests                                                                              # the AC work: about 8 min on one core
uv run pytest paper3_ac_screening/tests/test_extensions_nonlinear.py -k "direct_pair or qlim or evaluate_limited"
```

## Figures of the AC paper (J3)

| What | Command | Time | Output |
|---|---|---|---|
| One screened-out pair: error bars and the box map | `h18_example_pair.py case118` | 20 s | `example_pair_case118.json` |
