# 02 · Corrective redispatch for P6 in DC (Part E, paper J2)

TPL-001 category P6 is a sequence of three steps:
1. the system rides through the first outage on emergency ratings;
2. operators adjust, and flows return to normal ratings;
3. the second outage hits at the adjusted dispatch. Emergency ratings apply again, and a second corrective action is allowed, including non-consequential load loss.

Part E states that sequence as an optimization and solves it exactly in DC. The full record of the DC part is [`part_e_corrective_scopf_dc.md`](../notes/part_e_corrective_scopf_dc.md) (E.1–E.4, E.6, E.7, E.9).

## E.1–E.4: the problem and its exact DC solution

For one first contingency `k`:

```
minimise    c'|u| + rho * sum_j ( c'|v_j| + pi * 1'sigma_j )
subject to  (I)   post-k flows                                 <= R^E   (data check)
            (II)  post-k at u                                  <= R^N
            (III) post-(k, j) at u                             <= R^E   for every j
            (IV)  post-(k, j) at u + v_j, with load loss sigma_j <= R^N  for every j
            u in the ramp box, 1'u = 0;  (v_j, sigma_j) in their boxes, 1'v_j + 1'sigma_j = 0
```

- **Solution.** Row and column generation (`scopf.CorrectiveSCOPF`). Every `(m, j)` row is separated exactly and vectorized. A second stage `(v_j, σ_j)` is created only when its rows are violated at zero.
- **Why the result is exact.** An inactive second stage is feasible at zero cost. So the final LP optimum is the optimum of the full problem, proved by LP duality.
- **Outcomes per k.**
  - `secure_no_action`;
  - `secure_redispatch`;
  - `secure_with_load_loss`;
  - `insecure`, with a phase-1 infeasibility proof;
  - `p1_violation`, when (I) fails.
- **Tests.** E-T1 reduces to Part B at `κ = 1`. E-T2 equals the fully written-out LP. E-T3 is monotone in `κ`. E-T4 restores a base outside unit limits. All are in [`paper1_linear_bounding_sets/tests paper2_beyond_branches/tests/test_scopf.py`](../../paper1_linear_bounding_sets/tests paper2_beyond_branches/tests/test_scopf.py).

**Results** (λ = 1.0, 10% ramps), as insecure / secure without action / secure with redispatch / secure with load loss:

| System | κ = 1.0 | κ = 1.2 | Time per first contingency |
|---|---|---|---|
| IEEE 118 (all 177) | 68 / 44 / 65 / 0 | 33 / 44 / 85 / 15 | 5 s in total |
| ACTIVSg200 (all 173) | 129 / 27 / 17 / 0 | 84 / 27 / 27 / 35 | 20–46 s in total |
| ACTIVSg2000 (every 5th: 552) | 360 / 145 / 47 / 0 | 190 / 145 / 64 / 153 | 0.45 s / 1.8 s |

Emergency ratings together with the second action halve the insecure count on IEEE 118 by κ = 1.2. Part B's single-rating reading overstates P6 insecurity.

**Multi-element first stages (E.9).**
- `first_set`: breaker-defined events on synthetic ring substations.
- Consequential islanding, with slack-islanded detection.
- Ratings calibrated on generator loss too (`ratings="all_p1"`).
- Distributed slack pickup (`pickup="distributed"`).

## Code, scripts and data

| Piece | Code | Scripts (`paper2_beyond_branches/scripts/`) | Data (`paper2_beyond_branches/results/`) |
|---|---|---|---|
| DC corrective SC-OPF | `linear.scopf.CorrectiveSCOPF`, `check_against_part_b` | `e1_scopf` | `e1_*.json` |
| Node-breaker events (E.9) | `linear.scopf` (`first_set`), and the umbrella repository's `ctgsuite nodebreaker-run` | — | umbrella `results/` |

Tests: [`paper1_linear_bounding_sets/tests paper2_beyond_branches/tests/test_scopf.py`](../../paper1_linear_bounding_sets/tests paper2_beyond_branches/tests/test_scopf.py) (E-T1–E-T4, multi-element first stages, distributed pickup).

## What is open

- **The general P6 problem in AC.** Emergency ratings, the second stage and load loss are solved here in DC; the AC bracket does not have them yet.
