# Quantified comparison with Kaplunovich & Turitsyn (2016)

Compares this work (minimum bounding set S* + best-first search) with the N-2 filter of Kaplunovich & Turitsyn, *Fast and reliable screening of N-2 contingencies*, IEEE Trans. Power Syst. 31(6), 2016. The filter numbers come from the reimplementation in `code/kt_filter.py`, not the authors' code. Every number below is recomputed from `results/` by `code/kt_compare.py`, which writes `results/kt_compare.json`.

**Coverage.** 19 operating points:
- 14 with synthetic ratings: IEEE 118, ACTIVSg200 and PEGASE 1354 at λ = 0.6–1.0, plus PEGASE 2869 at λ = 0.8.
- 5 with native RATE_A: ACTIVSg200 at λ = 1.0–1.2 and ACTIVSg2000 at λ = 1.0–1.1.

ε = 0.02 throughout.

## Headline numbers

A ratio above 1 means this work is better. "Wins" counts the points where it is better.

| Measure | Range (filter ÷ this work) | Geometric mean | Wins |
|---|---|---|---|
| **Contingency set to study.** The filter's output is every violating pair; this work's is \|S*\| | 1.1× – 4,289× | 6.1× | 19 / 19 |
| **Total operations.** Exact evaluations plus bound computations; synthetic ratings only | 2.5× – 84× | 8.2× | 14 / 14 |
| **Exact pair–branch evaluations** | 0.12× – 1,014× | 10.9× | 15 / 19 |
| **Wall-clock time, large systems** (PEGASE 1354, PEGASE 2869, ACTIVSg2000) | 5.3× – 23× | 11.2× | 6 / 6 |
| **Wall-clock time, small systems** (IEEE 118, ACTIVSg200) | 0.45× – 3.1× | 0.84× | 3 / 13 |
| **Missed violations** | 0 for both methods | — | tie |

## 1. Size of the contingency set (the main goal of this project)

The filter guarantees a complete list of violating N-1-1 pairs, and a planner would have to study all of them. S* is the smallest set of sequences that contains a worst case for every violated criterion. It is smaller than the filter's list at every operating point:

- **Synthetic ratings:** 1.1× – 4.9× smaller (geometric mean 2.2×). The gap widens with stress. For example, on ACTIVSg200 the ratio goes from 2.2× at λ = 0.6 to 4.9× at λ = 1.0.
- **Native ratings, without an N-1 margin:**
  - ACTIVSg2000, λ = 1.0: 33,537 violating pairs vs. 673 sequences in S* (50×).
  - ACTIVSg2000, λ = 1.1: 3,795,571 vs. 885 (4,289×).
  - ACTIVSg200, λ = 1.2: 14,723 vs. 15 (982×).

**Caveat.** This gain comes from the formulation (Proposition 1, the minimum hitting set of the tie sets), not from the search algorithm. The filter evaluates every surviving triple exactly, so its output could be post-processed into the same S*. Kaplunovich & Turitsyn did not define such a set. The improvement should be credited to the "minimum bounding set" idea.

## 2. Computational work

**Total operations.** The fair unit counts both exact evaluations and bound computations, because the filter's cost is dominated by its bounds:

- The filter spends **1.2× – 2.7× the brute-force operation count** on every synthetic case (6.2× on native ACTIVSg200 at λ = 1.2). Its bound computations alone exceed brute force everywhere.
- The search spends **0.02× – 0.56× of brute force**: 0.02 on PEGASE 2869 and 0.56 on ACTIVSg200.
- The search therefore needs **2.5× – 84× fewer total operations** than the filter at all 14 points where both counts exist. The advantage grows with size: about 5× on IEEE 118, 3–4× on ACTIVSg200, 30–48× on PEGASE 1354 and 84× on PEGASE 2869.

**Exact evaluations only.** This measure is mixed:

- **The filter is better at light load.** At λ = 0.6 it needs 0.55× (IEEE 118), 0.35× (ACTIVSg200) and 0.12× (PEGASE 1354) of the search's evaluations. On native ACTIVSg200 at λ = 1.0 it needs 0.84×. It drops whole first contingencies that bring no branch near its rating.
- **The search is better under stress.** It needs 24× fewer at λ = 1.0 on IEEE 118, 25× on ACTIVSg200, 82× on PEGASE 1354, 83× on PEGASE 2869 at λ = 0.8, 153× on native ACTIVSg2000 at λ = 1.0 and 1,014× at λ = 1.1.

Measured against brute force, the filter's reduction in exact evaluations falls from about 750× at λ = 0.6 to about 5–7× at λ = 1.0, and to about 1.2× on native ACTIVSg2000 at λ = 1.1. The search's reduction stays between 126× and 3,848×.

**Wall-clock time** (single core, Python):

- **Large systems.** The search is 5.3× – 23× faster than the filter: 54–72 s vs. 6–13 s on PEGASE 1354; 1,356 s vs. 64 s on PEGASE 2869; 546 s and 1,183 s vs. 39 s and 52 s on ACTIVSg2000.
- **The filter is slower than brute force on PEGASE 1354 and ACTIVSg2000.** The search is faster than brute force on all large systems.
- **Small systems.** Both methods finish in 0.1–0.3 s. The filter is as fast or up to 2.2× faster. The one exception is native ACTIVSg200 at λ = 1.2, where the search is 3.1× faster.

## 3. Guarantees

| Property | Kaplunovich & Turitsyn | This work |
|---|---|---|
| Misses no violation in the DC model | Yes | Yes. The worst case of every criterion matched brute force, with 0 mismatches at all 19 points |
| Answer is a provably minimum study set | No; it lists all violators | Yes (Prop. 1, exact integer program) |
| A-priori bound on work | None. The authors call the method "heuristic from a viewpoint of computational complexity" | Per-criterion weak-evaluation bound (Thm. 5). It is loose, and finite for only about half the criteria on IEEE 118 |
| Ranking-rule soundness | Not addressed | Thm. 2 shows that ranking rules can miss the worst sequence; observed in 6/78, 40/120 and 51/657 criteria |
| Voltage criteria | No | Two linear voltage models with a-priori and a-posteriori bounds |
| Several study cases | No | Envelope S* is about half the sum of the per-case sets |

## 4. Where the filter is still better, and limits of this comparison

- At light loading the filter needs fewer exact evaluations, and on systems of about 200 buses it is often faster in wall-clock time. Combining its first-contingency screen with the search is still open. Adding only the cap changed the work by less than 1%.
- The two methods have different targets. The filter lists every violating pair; the search finds the worst pair of each criterion.
- The filter is a reimplementation from the published description. The original paper reports a "30–1000 fold acceleration … in comparison with naïve brute-force approach". It used different systems (Polish cases, IEEE 300) and counted cost differently, so its speedups cannot be compared directly with the numbers here.
- Bound computations and exact evaluations are both O(1) scalar operations on precomputed LODFs, but they are not identical in cost. The wall-clock column is the cross-check.

## Suggested sentence for the paper (Sec. VIII-E)

> Over the 14 synthetic-rating cases, the search needed 2.5 to 84 times fewer total operations (evaluations plus bound computations) than the filter of [6], whose operation count exceeded brute force in every case; on the three largest systems it was 5 to 23 times faster in wall-clock time. The minimum set was 1.1 to 4.9 times smaller than the filter's list of violating pairs with synthetic ratings and up to 4,289 times smaller with native ratings.
