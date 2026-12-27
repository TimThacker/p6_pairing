# 11. The case studies, number by number (Sec. VIII, Tables I–III, Figs. 2–4)

Almost every number below can be regenerated from `data/` with `p6bound.common.data.table_I()`, `table_II()` and `table_III()`, or by running notebook 11. The exceptions are the ranking-rule counts (6/78, 40/120, 51/657, and the 1,428th-of-1,429 element). They come from `paper1_linear_bounding_sets/study/ranks.py`, whose output is not stored, but notebook 04 recomputes the IEEE 118 count.

## 11.1 Units of work

| Unit | Definition | Used in |
|---|---|---|
| **Pair** | An unordered pair of non-bridge branches that does not island the network | Pair counts |
| **Evaluation** (thermal) | eq. (3) computed for **one pair at one monitored branch** | Table I "Search evals.", the reduction factor, Fig. 3 |
| **Evaluation** (voltage) | Theorem 4(ii)'s value for **one pair at one PQ bus** | Table II |
| **Bound computation** | One weak score or one strong cap | Search-effort text, KT comparison |
| **Pair solve** (voltage) | One small $K_O$ solve, which gives the pair's value at every bus | Table II "Solved" |

**Why evaluations exceed pairs.** Brute force evaluates every pair at every monitored quantity:

| System | Pairs | Monitored | Brute-force evaluations |
|---|---|---|---|
| IEEE 118 (thermal) | 15,502 | 186 branches | $2.9\times10^6$ |
| PEGASE 2869 (thermal) | 7,231,965 | 4,582 branches | $3.3\times10^{10}$ |
| PEGASE 2869 (voltage) | ≈ 7.23 million | 2,359 PQ buses | $1.7\times10^{10}$ |

The search's count is also per criterion. So "14.9 million search evaluations" on PEGASE 2869 does not mean the search looked at 14.9 million different pairs. It means 14.9 million (pair, criterion) evaluations, about 2,000 per searched criterion.

**Conservative counting.** One brute-force evaluation gives both directions of a branch, and both voltage limits of a bus. The search may evaluate the same pair once per direction. All reduction factors are therefore conservative for the search.

## 11.2 Table I: the effect of loading (thermal, ε = 0.02)

| Column | Meaning | Source key in `results_<case>.json` → `runs[]` |
|---|---|---|
| Violated criteria | Number of $(m,\sigma)$ whose worst pair exceeds $R_m$ | `violated` (= `bf_violated`) |
| Violating pairs | Number of pairs that violate **some** criterion | `viol_pairs` |
| $\lvert S^*\rvert$ | Minimum hitting set of the tie sets | `S_min` |
| Search evals. | Evaluations by Algorithm 1 over all criteria | `evals_weak + evals_strong` |
| Reduction | Brute-force evaluations ÷ search evaluations | `bf_flow_evals / (evals_weak + evals_strong)` |

**Three patterns.**
1. **$|S^*|$ is small.** It is at most the number of violated criteria, and usually about half of it. One pair is the worst case of several branches.
2. **Violating pairs grow faster than $|S^*|$ under stress.** On PEGASE 1354 the ratio of violating pairs to $|S^*|$ is $151/93=1.6$ at λ = 0.6 and $2221/637=3.5$ at λ = 1.0. That is the "ratio rises from 1.6 to 3.5" sentence. A filter that lists all violating pairs hands the planner a list that grows much faster than the list that is actually needed.
3. **The reduction shrinks under stress and grows with size.** Under stress more pairs have bounds above the rating, so more must be evaluated. In larger systems most pairs are weakly coupled ([doc 04](04_coupling_budget_and_multibranch.md)).

**908 vs 893 on PEGASE 2869.** The search returns one maximizer per criterion, which gives 908 distinct pairs. With ties, the exact minimum hitting set is 893. Collecting tie sets during the search (continuing while $t\ge$ best) and then solving the hitting set gives 893.

**Exactness.** In every run that has a brute-force reference, the search returned the brute-force maximum for every violated criterion and found no violation elsewhere: `mismatches = 0` in every record. These runs cover:
- all λ from 0.6 to 1.0 on the three smaller systems;
- λ = 0.8 on PEGASE 2869;
- ε from 0.01 to 0.3 on IEEE 118 and ACTIVSg200, to 0.1 on PEGASE 1354, and to 0.05 on PEGASE 2869.

## 11.3 Figs. 3 and 4

- **Fig. 3** plots the reduction against λ at ε = 0.02, one curve per system (`p6bound.common.data.table_I()` over all λ).
- **Fig. 4** plots evaluations per searched criterion against ε at λ = 0.8. The worst-case values are identical for every ε. The minimum effort is near ε = 0.01–0.02 ([doc 06](06_best_first_search.md), 6.6).

## 11.4 Search time

The times exclude the shared factorization: PTDF, LODF and $Q$, which brute force needs too.

| System | Search (s) | Brute force (s) | Speedup |
|---|---|---|---|
| IEEE 118 (λ = 0.8) | 0.13 | 0.08 | none |
| ACTIVSg200 | 0.26 | 0.06 | none |
| PEGASE 1354 | 9.7 | 48 | ≈ 5× |
| PEGASE 2869 | 64 | 1,494 | ≈ 23× |
| ACTIVSg2000 (native) | 39–52 | 353–368 | ≈ 7–9× |

On small systems, the vectorized NumPy brute force is faster than the interpreted Python heap loop. The search's advantage appears when the number of pairs is large enough that skipping most of them outweighs the loop overhead.

## 11.5 Comparison with the Kaplunovich–Turitsyn filter (Sec. VIII-D)

**The two methods target different things.**
- **The filter** lists **every** violating pair. It removes monitored branches and second outages shown safe by LODF bounds, iterates until nothing changes, and evaluates what remains.
- **The search** finds the **worst** pair of each criterion.

**Who needs fewer evaluations depends on loading, not size** (`paper1_linear_bounding_sets/results/kt_compare.json`):

| | λ = 0.6 (light) | λ = 1.0 (stressed) |
|---|---|---|
| IEEE 118 | filter ≈ ½ of search | search 24× fewer |
| ACTIVSg200 | filter ≈ ⅓ of search | search 25× fewer |
| PEGASE 1354 | filter ≈ ⅛ of search | search 82× fewer |
| PEGASE 2869 (λ = 0.8) | — | search 83× fewer |

- **Light loading favours the filter.** It drops whole first contingencies that bring no branch near its rating.
- **Stress favours the search.** The filter's candidate lists grow quickly.
- **Total operations.** Counting bound computations too, the search needed 2.5–84× fewer operations than the filter in all 14 synthetic-rating cases. The filter's bound computations alone exceed brute force everywhere.
- **Wall clock on PEGASE.** The filter took 54–72 s on PEGASE 1354 and 1,355 s on PEGASE 2869, about the same as brute force. The search took 6–14 s and 64 s.

## 11.6 Native ratings, several study cases, ranking rules (Sec. VIII-E)

**Native ratings.** RATE_A, with no guaranteed N-1 margin (`paper1_linear_bounding_sets/results/native_*.json`):
- **ACTIVSg200**, λ = 1.0, 1.1, 1.2: $|S^*|$ = 6, 12, 15, and the search needed 1,187–2,151× fewer evaluations.
- **ACTIVSg2000**, λ = 1.0:
  - nine branches are already overloaded by some single outage, so Proposition 2 does not apply to them;
  - 673 sequences bound 961 violated criteria;
  - the search needed 5.6 million evaluations, about 2,200× fewer than brute force, and ran about 9× faster;
  - the filter needed $8.5\times10^8$.
- **ACTIVSg2000**, λ = 1.1:
  - every non-islanding pair violates some criterion (3.8 million violating pairs);
  - 885 sequences bound all criteria;
  - the search stayed exact.

**Several study cases.** These are λ = 0.6, 0.8 and 1.0, plus an alternative dispatch at λ = 0.8 (`paper1_linear_bounding_sets/results/multicase_*.json`):

| System | Envelope $\lvert S^*\rvert$ | Sum of per-case $\lvert S^*\rvert$ |
|---|---|---|
| IEEE 118 | 109 | 210 |
| ACTIVSg200 | 78 | 192 |
| PEGASE 1354 | 758 | **1,524** |

**Ranking rules.** See [doc 05](05_ranking_rules_and_hidden_amplification.md): the top-10 rule misses 6/78, 40/120 and 51/657 worst sequences.

## 11.7 Adjustment (Sec. VIII-F)

See [doc 09](09_adjustment_and_helly.md), 9.5.

## 11.8 Table II: voltage criteria in the energy model (λ = 1.0, ε = 0.02)

| Column | Meaning |
|---|---|
| PQ buses | Number of PQ buses. Each has up to two criteria (low and high) |
| Violated criteria | Voltage criteria whose worst pair crosses 0.95 or 1.05 p.u. |
| Violating pairs | Pairs that violate some voltage criterion |
| $\lvert S_V^*\rvert$ | Minimum hitting set |
| Strong pairs | Share of pairs with $c_{kj}>\varepsilon$ (or $c\ge1$) |
| Solved | Share of pairs whose $K_O$ system the search ever solved |
| Search evaluations | Search evaluations, counted per criterion |
| Brute-force evaluations | Non-collapsing pairs × PQ buses |
| Reduction | Brute force ÷ search |
| Search time | **Includes** computing the couplings of all pairs |
| Mismatches | Criteria where the search's worst value or tie set differs from brute force (all 0) |

| System | Violated | $\lvert S_V^*\rvert$ | Strong | Solved | Reduction | Search / brute (s) |
|---|---|---|---|---|---|---|
| IEEE 118 | 34 | 25 | 25.1% | 28% | 168 | 0.4 / 0.2 |
| ACTIVSg200 | 119 | 25 | 42.6% | 5% | 259 | 0.3 / 0.2 |
| PEGASE 1354 | 418 | 162 | 3.8% | 18% | 3,273 | 22.8 / 61.6 |
| ACTIVSg2000 | 1,205 | 532 | 6.4% | 3% | 23,680 | 68.3 / 427.2 |
| PEGASE 2869 | 960 | 344 | 1.7% | 12% | 14,690 | 117.9 / 1,181.8 |

**Two notes on reading it.**
- **The quarter to two-fifths figure is the strong set.** On the two small systems the **strong set**, not the minimum set, is a quarter to two-fifths of all pairs. The minimum set there is 25 pairs out of about 15,000.
- **Units.** The reduction uses pairs × PQ buses for brute force. Counting pairs × criteria instead roughly doubles every reduction (`reduction_criteria` in `table_II()`). The paper uses the smaller, conservative number.

**Ties.** They are rare for voltage in the energy model: at most two maximizing pairs (ACTIVSg2000). In the rev3 decoupled model, by contrast, thousands of pairs tied within $10^{-9}$ p.u. on large systems.

## 11.9 Table III: three linear voltage models against AC (IEEE 118)

See [doc 10](10_ac_certificates_and_gaps.md), 10.3, finding 3. The rows "violated / $|S_V^*|$" of each model refer to **that model's** own criteria and sets: energy 26/19 and 34/26, linearization 22/14, decoupled 13/8 and 17/11. They are not AC counts. The AC counts are in the first row: 23 (21 low, 2 high) with $|S^*|=13$ at λ = 0.8, and 30 (29 low, 1 high) with $|S^*|=23$ at λ = 1.0.
