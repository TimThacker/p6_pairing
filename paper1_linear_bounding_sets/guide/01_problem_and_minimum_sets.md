# 1. The problem and the minimum bounding set (paper Sec. I–II)

## 1.1 What is being counted

An N-1-1 study removes one element, allows the system to adjust, and then removes a second element. With $|E|$ eligible elements there are $|E|(|E|-1)$ **ordered** sequences. Each sequence must be checked against every monitored facility, so the comprehensive study grows quadratically in $|E|$, multiplied by the number of monitored branches and buses.

Without adjustment between the outages, the post-pair network is the same whichever element fails first. The pair change of eq. (3) is symmetric in $k$ and $j$, so only $|E|(|E|-1)/2$ **unordered** pairs need study. With adjustment (Sec. VI) the order matters again, because the adjustment is chosen after the first outage only.

| System | Buses | Branches | Bridges | Non-bridge elements $\lvert E\rvert$ | Unordered pairs | Islanding pairs |
|---|---|---|---|---|---|---|
| IEEE 118 | 118 | 186 | 9 | 177 | 15,576 | 74 |
| ACTIVSg200 | 200 | 245 | 72 | 173 | 14,878 | 155 |
| PEGASE 1354 | 1,354 | 1,991 | 561 | 1,430 | 1,021,735 | 573 |
| PEGASE 2869 | 2,869 | 4,582 | 778 | 3,804 | 7,233,306 | 1,341 |

(See `paper1_linear_bounding_sets/results/results_*.json`, keys `buses`, `branches`, `bridges`, `E`, `pairs`, `island_pairs`. The brute-force count of PEGASE 2869 is 7,231,965 non-islanding pairs × 4,582 branches = 3.3 × 10¹⁰ evaluations.)

**Scope.** The paper treats only two-branch-outage sequences: transmission circuits and transformers. NERC P6 also admits shunt devices and single DC poles. Branch pairs already show the full combinatorial difficulty, and shunt outages would fit the voltage model as bus-local terms (Discussion), but they were not studied.

## 1.2 Criteria and violations

A **criterion** is one monitored quantity with a direction:

- **Thermal.** $\chi=(m,\sigma)$, the flow on branch $m$ in direction $\sigma=\pm1$. Its normalized value for pair $p$ in study case $\theta$ is $\varphi_\chi(p,\theta)=\sigma f^p_m/R_m$, and it is **violated** when $\max_p \varphi_\chi > 1$.
- **Voltage.** At a PQ bus $i$ there are two criteria: $V_i \ge V^{\min}$ ($s=-1$) and $V_i\le V^{\max}$ ($s=+1$). The pair value is $s\,\Delta V^{kj}_i$, compared with the margin $V^0_i - V^{\min}$ or $V^{\max}-V^0_i$.

Criteria that are already violated in the base case are excluded. They are not caused by the outages, and the paper assumes a clean base case. On IEEE 118 at $\lambda=1.0$ this removes 2 voltage criteria. On PEGASE 1354 it removes 284.

**Why the thermal value is normalized.** The ratio form makes "violated" mean $\varphi>1$ for every branch, whatever its rating. All statements about the worst pair are unchanged, because $R_m$ is fixed per criterion.

## 1.3 Definition 1: a bounding set

> A set $S$ of sequences **bounds** a criterion family $F$ if, for every study case $\theta$ and every **violated** criterion $\chi$, the maximum of $\varphi_\chi(\cdot,\theta)$ over $S$ equals its maximum over all sequences.

Four points about this definition:

1. **Only violated criteria count.** A criterion that no pair violates needs no representative, because the study has nothing to document for it. This is why $|S^*|$ is small even on large systems.
2. **The worst value must be reproduced exactly**, not approximated. A planner who studies $S$ sees the same worst flow on every violated branch as a planner who studies everything. Corrective actions must cover that worst case.
3. **It bounds the model in which $\varphi$ is computed.** Thermal sets bound DC flows. Voltage sets bound energy-model voltages. Neither bounds AC quantities (Sec. VII and VIII-H, and [doc 10](10_ac_certificates_and_gaps.md)).
4. **It must be recomputed when the network changes.** A corrective action that changes the topology or the dispatch changes every $\varphi$.

## 1.4 Why the minimum is "one maximizer per criterion" or a hitting set

A set $S$ bounds $F$ **if and only if** it contains, for every violated criterion, at least one pair that attains that criterion's maximum. Let $T_\chi$ be the set of maximizers (the *tie set*) of criterion $\chi$. Then:

$$S \text{ bounds } F \iff S\cap T_\chi \ne\emptyset \text{ for every violated } \chi.$$

So a **minimum** bounding set $S^*$ is a **minimum hitting set** of the family $\{T_\chi\}$:

- **No ties** (every $|T_\chi|=1$). $S^*$ is simply the set of distinct worst pairs, and $|S^*|$ is at most the number of violated criteria. It is usually much smaller, because one pair is often the worst case of several branches.
- **Ties.** A pair can be the worst for several criteria at once. Choosing tie-breakers well can then shrink the set, which is what the hitting-set solve does.

Minimum hitting set is NP-hard in general. Here the instances are tiny (at most 6 tied maximizers per criterion in the thermal studies, at most 2 in the voltage studies), and `scipy.optimize.milp` solves them exactly in milliseconds (`p6bound.linear.hitting`).

**Small example.** Suppose there are three violated criteria with tie sets $\{(1,2),(3,4)\}$, $\{(3,4),(5,6)\}$ and $\{(7,8)\}$. One maximizer per criterion, chosen carelessly, can give $\{(1,2),(5,6),(7,8)\}$, three pairs. The minimum hitting set is $\{(3,4),(7,8)\}$, two pairs. This is why PEGASE 2869 reports 908 sequences from the search (one maximizer per criterion) against $|S^*|=893$.

**Several study cases.** With several cases $\Theta$, the family is indexed by (case, criterion). The **envelope set** is the minimum hitting set over all of them together. On IEEE 118, ACTIVSg200 and PEGASE 1354 the envelope over four cases had 109, 78 and 758 sequences, against per-case sums of 210, 192 and 1,524 (`paper1_linear_bounding_sets/results/multicase_*.json`). A pair that is worst somewhere in one case is often worst somewhere in another.

## 1.5 Why the size of S* matters and the size of "violating pairs" does not

Two different lists can come out of an N-1-1 screen:

- **All violating pairs** (what the Kaplunovich–Turitsyn filter returns). This list grows quickly with stress: on PEGASE 1354 it goes from 151 to 2,221 pairs between $\lambda=0.6$ and $1.0$.
- **$S^*$** (what this paper computes). Over the same range it goes from 93 to 637.

The ratio of violating pairs to $|S^*|$ therefore rises from $151/93\approx1.6$ to $2221/637\approx3.5$. This is the "ratio rises from 1.6 to 3.5" sentence of Sec. VIII-B. Under stress, many pairs violate the same criterion, but only one of them is needed.

With native ratings, which give no N-1 margin, the gap is dramatic. On ACTIVSg2000 at $\lambda=1.1$ every non-islanding pair violates something (3.8 million violating pairs), yet $|S^*|=885$ (`paper1_linear_bounding_sets/results/native_ACTIVSg2000.json`).

## 1.6 Ratings used in the studies

The IEEE and PEGASE cases do not carry ratings meant for DC thermal studies. On PEGASE, 3–4% of branches exceed their rating in the base case. The studies therefore use

$$R_m = 1.25\,\max(F_m, F_{25}),$$

where $F_m$ is the largest DC flow on $m$ over all non-bridge single outages, and $F_{25}$ is the 25th percentile of the $F_m$. The factor 1.25 is inherited from Kaplunovich and Turitsyn. The floor stops lightly loaded branches from getting unrealistically small ratings.

A loading factor $\lambda$ scales all injections with the ratings held fixed, so every case with $\lambda<1.25$ is N-1 secure. Sec. VIII-E repeats the study with the native RATE_A of the ACTIVSg systems, where N-1 security is not guaranteed. See `p6bound.linear.search.setup`.

## 1.7 Islanding pairs

A pair whose removal disconnects the network has $\kappa_{kj}=d_{kj}d_{jk}=1$, which makes the denominator of eq. (3) vanish. For example, two branches that together form a cut set, or a branch whose parallel partner is the other outage. The DC flow after such a pair is not defined without a rule for the islanded load, so these pairs are listed separately and excluded. Numerically the test is $1-\kappa_{kj}<10^{-9}$. Bridges (single branches whose removal islands the network, $\Phi_{kk}=1$) are excluded from $E$ altogether.
