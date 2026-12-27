# 01 · Parts A and B: non-branch elements and adjustment (linear model)

This guide covers the two linear gaps that manuscript v8 leaves open:
- **Branches only.** Definition 2 covers elements that remove a matrix term. Generators, HVDC poles and load losses change an injection instead.
- **Adjustment is weak.** The study code enumerated every row, and Theorem 6 proves a value, not an adjustment.

Both stay in the DC (and energy) model of the paper. The AC gap is in [the Parts C and D guide](../../paper3_ac_screening/docs/01_parts_C_D.md). The mathematics, the decisions and every measured number are in [`notes/linear/part_a_b_elements_adjustment.md`](../notes/part_a_b_elements_adjustment.md).

The idea that carries the paper's outage algebra over to these elements is stated in [`docs/README.md`](../README.md#from-the-paper-to-the-extensions).

## Part A: elements that are not branches

| Piece | Statement | Code | Check |
|---|---|---|---|
| Definition A1 | element = branch term $U\Sigma V^\top$ (rank ≥ 0) + injection change $r$ | `elements.GeneralizedModel` | `a1_check.py`, `a4_energy.py` |
| Theorem A1 | shift, then remove: $\Delta z=x^r+H^{-1}UK^{-1}(z+V^\top x^r)$ | `GeneralizedModel.dz` | 7e-14 (IEEE 118) to 2e-13 (PEGASE 2869) |
| Theorem A3 | cut-space budget $\sum_b\Pi_{bb}\tau_{gb}^2=1$: at most $1/(\varepsilon^2\delta)$ strong generator–branch pairs | `dc_generator_data` | 4e-16 on every system |
| Theorem A4 | generator-pair interaction is first order in participation | `_gg_interaction` | 1e-11 to 2e-13 |
| Mixed search | Algorithm 1 over BB, GB and GG streams merged by bound | `elements.MixedSearcher` | 0 mismatches against brute force on all four systems |

**Robustness.** IEEE 118 and ACTIVSg200 compare all criteria. PEGASE compares 80 and 40 sampled criteria (`a5_systems.py`); each criterion is an independent brute force, so a sample is an exact check of the criteria it covers. The evaluation reduction grows with size: 230× (IEEE 118), 156× (ACTIVSg200), 1,800× (PEGASE 1354), 4,300× (PEGASE 2869). Notebook: [12](../../paper2_beyond_branches/notebooks/12_non_branch_elements.ipynb).

## Part B: adjustment between contingencies

| Piece | Statement | Code |
|---|---|---|
| Proposition B2 | after $k$, $\lvert d^{(k)}_{mj}\rvert\le\xi^{(k)}_m/\sqrt{b_jQ^{(k)}_{jj}}$; immune rows are skipped and the rest scanned in bound order | `adjust.Adjuster.first(..., "search")` |
| Proposition B3 | rows unreachable within the cost level set of a known feasible adjustment can be dropped | same |
| Theorem B1 | the rows active at an optimal vertex are a witness, and number exactly $\lvert F\rvert-1+\delta$ when $k$ is secured and $\lvert F\rvert+\delta$ when insecure ($F$: LP variables strictly inside their bounds; $\delta$: active constraints in excess of the dimension) | `paper2_beyond_branches/scripts/b6_basis.py`: holds in 512 of 512 cases. The record field `b1_bound` is the count with $\delta=0$ |

**Robustness.**
- **Exactness.** The bound-based separation reproduces enumeration exactly: all first contingencies of IEEE 118 and ACTIVSg200 at six settings, and 40 sampled first contingencies of PEGASE 1354, with and without load interruption.
- **Witnesses.** The witness never exceeded the B1 bound. It equals $\lvert F\rvert-1$ for 92–100% of secured first contingencies, which is why witnesses stay at 4–12 rows while Helly allows $d+1$ (here $d=53$ to 260).
- **Speed.** Row evaluations drop 3–47×. Wall time does not yet, because the scan is interpreted Python and enumeration is one vectorized product. That is the open item for Part B.

Notebook: [13](../../paper2_beyond_branches/notebooks/13_adjustment_witnesses.ipynb).

## Map: piece → code → script → data → notebook

| Piece | Code | Scripts (`paper2_beyond_branches/scripts/`) | Data (`paper2_beyond_branches/results/`) | Notebook |
|---|---|---|---|---|
| A1–A4, mixed search | `elements` | `a1_check`, `a2_search`, `a4_energy`, `a5_systems` | `mixed_*.json`, `a5_*.json` | 12 |
| B1–B3, separation | `adjust` | `b1_check`–`b4_degen`, `b5_systems` | `adj_*.json`, `b5_*.json` | 13 |

Logs of the PEGASE runs are in `paper2_beyond_branches/results/logs/`.

## Open

- **Part B wall time.** Row evaluations drop 3–47×, but the scan is interpreted Python and enumeration is one vectorized product, so wall time does not drop yet.
- **Voltage rows under adjustment** (through $r(u)=Bu$ in the energy model) and generator voltage-control release (A.5) are not done.
