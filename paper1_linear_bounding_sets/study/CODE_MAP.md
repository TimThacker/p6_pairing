# Code map

All scripts run from this folder with Python 3.13 and NumPy, SciPy, pandapower and matpowercaseframes. ACTIVSg2000 is read from `case_ACTIVSg2000.m`; edit the path in the commands below.

## Core models
| File | Purpose |
|---|---|
| `dcmodel.py` | DC network, LODFs, cycle-space projector, pair algebra |
| `study.py` | DC thermal setup (ratings rule, pairs, cosines), brute force, and the best-first search (Algorithm 1) |
| `run_all_lib.py` | Shared helpers, including the exact minimum hitting set (`milp`) |
| `vdec.py` | Decoupled voltage model (paper Sec. V-A, Prop. 6), its search and brute force. `python3 vdec.py <case> <lams> <eps>` writes `vres_dec_<case>.json` |
| `lmodel.py` | Linearized AC model: exact 8×8 Woodbury pair algebra (paper Sec. V-B, Prop. 7) |
| `vsearch.py` | Voltage search and brute force for the linearized model, with absolute limits 0.95/1.05. `python3 vsearch.py <case> <TAG> linearized <lams> <eps>` writes `vres_<TAG>_linearized.json` |
| `vmodel.py` | Case loader (`load_net`) and a 2×2-stamp Q–V model used in the model comparison |
| `acmodel.py` | Rectangular AC Newton–Raphson for IEEE 118, Jacobian, branch stamps |

## Thermal (DC) studies
| File | Result |
|---|---|
| `run_all.py`, `run_rest.py`, `merge2869.py` | Search vs brute force on all systems, loadings and ε, giving `results_*.json` |
| `check_resid.py`, `resid_l2.py` | Interaction-bound checks on random triples, giving `resid_l2_*.json` |
| `workbound.py` | A priori work bound vs actual |
| `kt_filter.py` | Reimplemented Kaplunovich–Turitsyn filter, giving `kt_*.json` |
| `native_study.py` | Native RATE_A ratings, giving `native_*.json` |
| `multicase.py` | Envelope over several study cases, giving `multicase_*.json` |
| `ranks.py` | Ranking-rule misses |
| `redispatch.py` | Adjustment between contingencies with Helly witnesses, giving `redispatch_*.json` |
| `search_cap.py`, `cmp_cap.py`, `search_lazy.py` | Negative-result variants (first-contingency cap, lazy strong stream) |
| `struct2000.py` | Coupling structure of ACTIVSg2000 |

## Voltage studies
| File | Result |
|---|---|
| `vdec.py` | Decoupled model, all systems, giving `vres_dec_*.json` |
| `vsearch.py` | Linearized model, all systems, giving `vres_*_linearized.json` |
| `vcompare.py` | Accuracy of the linear voltage models against AC, giving `vcompare.json` |
| `vac2.py` | AC voltage minimum sets vs both linear models, giving `vac2.json` |
| `v_coupling_test.py` | Adds active-loss coupling to the decoupled model (negative result) |
| `vdiag.py` | Sign of the shunt part of B″, giving `vdiag.json` |
| `chain_v2.sh` | Runs every voltage study |

## AC studies (IEEE 118)
| File | Result |
|---|---|
| `ac_study.py`, `ac_analyze.py` | AC solution and per-pair Newton–Kantorovich guarantee for every pair, giving `ac_summary_*.json` |
| `ac_refine.py` | Minimum sets from the guarantees alone, giving `ac_refine_*.json` |
| `ac_classic.py` | Classical max-norm Kantorovich test, giving `ac_classic.json` |
| `ac_n1.py` | AC N-1 maxima for the MVA ratings, giving `ac_n1.json` |
| `ac_loads.py` | MVA loadings and voltages of every pair, giving `ac_loads_*.npz` |
| `ac_dcguided.py` | Rank of the AC worst pair in the DC ordering, giving `ac_dcguided.json` |

## Tables and figures
`make_tables2.py` (thermal tables), `make_vtables.py` (voltage and AC tables), `make_figs.py`, `make_figs2.py`, `make_acfig.py`.

## superseded/
These are kept for the record. They are not used in rev3.
- `vrun.py`: driver of the first decoupled study, replaced by `vdec.py`.
- `vac.py`: AC comparison with relative voltage limits, replaced by `vac2.py`.
- `v_vs_ac.py`: AC comparison of the decoupled model, low voltage only, replaced by `vac2.py`.
- `chain_v.sh`: first voltage run chain, with relative limits.

## Energy (symmetric) linear AC model — investigation, Oct. 6, 2026
See `reports/voltage_exact_investigation.md`.
| File | Purpose |
|---|---|
| `emodel.py` | Dense energy model for IEEE 118 (lossless network, base losses as fixed injections, rectangular, PV by tangent coordinates) |
| `esearch.py` | Scalable energy model, a priori cosines, exact search vs brute force, all-pair bound check. `python3 esearch.py <case> <lams> <eps_list> [charging\|series] [nobf]` writes `eres_<case>_<ch\|ser>.json` |
| `estudy.py` | IEEE 118: structure, bound validity and AC voltage accuracy of the energy model against rev3 (needs `ac_loads_*.npz`), giving `estudy_118.json` |
| `ethermal.py` | IEEE 118: thermal (MVA) criteria in the energy model against AC and DC (needs `ac_n1.json`), giving `ethermal_118.json` |
| `make_etable.py` | Rows of the rev5 voltage table (`tab_voltage_e.tex`) and summary numbers (`etable_summary.json`) from the `eres_*_ch.json` files; brute-force unit is pairs × PQ buses |
| `coll2000.py` | ACTIVSg2000: pairs flagged by the inertia test, their couplings, and whether AC Newton from the base converges, giving `coll2000.json` |
| `chk2869.py` | PEGASE 2869: locates the two rounding-level (1e-13 p.u.) exceedances of the stamp bound |
| `remainder_check.py` | IEEE 118: AC-minus-energy-model voltage error per pair against coupling, eigenvalue margin of C and the a priori proxy ‖s‖/μ, giving `remainder_check_118.json` (rev5 Discussion) |
