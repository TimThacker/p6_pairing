# 6. The best-first search (Sec. IV, Algorithm 1, Theorem 3, Proposition 2, Figs. 3–4)

## 6.1 The task for one criterion

Fix a study case and one criterion, say $(m,\sigma)$: the flow on branch $m$ in direction $\sigma$. We want
$$v^* = \max_{p}\, v(p),\qquad v(p)=\sigma f^p_m,$$
over all non-islanding pairs $p=(k,j)$ with $m\notin\{k,j\}$, and a maximizer, **if** $v^*$ exceeds the rating $R_m$. Brute force evaluates $v(p)$ for every pair. The search uses upper bounds to avoid most of these evaluations, but returns exactly the same answer.

## 6.2 Vocabulary

| Term | Meaning |
|---|---|
| **Evaluation** | One exact computation of eq. (3) for **one pair at one monitored branch** (or, for voltage, one pair at one PQ bus). This is the unit of work in Tables I and II. Brute force needs (number of pairs) × (number of monitored branches) evaluations. That is why evaluation counts are larger than pair counts: 7.2 million pairs × 4,582 branches = $3.3\times10^{10}$ on PEGASE 2869. |
| **Score** | The weak score $w_k=\sigma\Delta^k_m+\omega\,\xi_m|S_k|$ of one element for the current criterion (eq. (7)). There are $\lvert E\rvert$ scores per criterion. Each costs about as much as one evaluation, and they are counted as **bound computations**, not evaluations. |
| **Bound** | An upper bound on a pair's value. For a weak pair it is $\sigma f_m+w_k+w_j$. For a strong pair it is the cap $b(p)$. |
| **Weak / strong pair** | Strong: $\lvert c_{kj}\rvert>\varepsilon$, listed individually with a cap. Weak: everything else, never listed, represented through the scores. |
| **Heap** | A priority queue that always gives back its largest entry first. Here it holds candidate pairs keyed by their bound. |
| **Pop** | Remove the top (largest-bound) entry from the heap. In Algorithm 1 a pair is **evaluated only when it is popped**. Pairs that are never popped are never evaluated. Their bounds were too small to matter. |
| **Immune criterion** | A criterion that no pair can violate according to the bounds alone (eq. (8)). It is discarded before any pair is touched. |

## 6.3 Two streams of candidate pairs

**Strong stream.** These are the strong pairs that avoid $m$. Each has the cap
$$b(p)=\min\Big(\sigma f_m+\xi_m\sqrt{W_p},\;\; \sigma f_m+\sigma\Delta^k_m+\sigma\Delta^j_m+\frac{|c|}{\sqrt{1-|c|}}\xi_m\|s\|\Big),$$
from the energy cap and the $\ell_2$ interaction bound of Proposition 1. The list is sorted once by cap.

**Weak stream.** There may be millions of weak pairs, so they are never written down. Their bounds are $\sigma f_m + w_k + w_j$, a **sum of two entries of one sorted list**. Sort the $|E|$ scores once in decreasing order, $w_{(0)}\ge w_{(1)}\ge\cdots$, and picture the upper triangle of the matrix $M_{ab}=w_{(a)}+w_{(b)}$, $a<b$:

```
        b=1    b=2    b=3    b=4  ...
a=0   [0,1]  [0,2]  [0,3]  [0,4]
a=1          [1,2]  [1,3]  [1,4]
a=2                 [2,3]  [2,4]
...
```

The entries decrease to the right and downward, and the largest is $(0,1)$. The **heap walk** (`p6bound.linear.search.pair_sum_stream`) works like this:

1. Push $(0,1)$.
2. Pop the largest entry. It is the next pair in decreasing order of bound.
3. Push its right and lower neighbours, $(a,b+1)$ and $(a+1,b)$, if they have not been pushed before.
4. Repeat.

Each pop produces the next weak pair in exact bound order. The heap never holds more than about $|E|$ entries, and a pair costs $O(\log|E|)$ to produce.

A popped weak pair is **skipped** without evaluation if it is actually strong (it is handled by the other stream), islanding, or contains $m$.

## 6.4 Algorithm 1

```
if criterion is immune by (8): return "no violation"
sort weak scores and strong caps (decreasing); heap <- (0,1); best <- -inf
loop
    t <- max( sigma f_m + top of weak heap,  next strong cap )      # the next bound
    if t <= max(best, R_m): break                                   # nothing left can matter
    pop that pair p                     (weak pop: push its two successors)
    skip p if strong, islanding, or contains m
    evaluate v(p) by (3)                 # one EVALUATION
    if v(p) > best: best, p* <- v(p), p
return (best, p*) if best > R_m else "no violation"
```

**Why the stopping rule is correct.** The two streams are merged by bound, so pairs leave the search in decreasing order of their bounds. When the next bound $t$ is at most $\max(\text{best},R_m)$, every pair not yet popped has bound at most $t$, so its value is at most $t$. It cannot beat the best value found, and it cannot violate the rating. Nothing unevaluated can change the answer.

**The two thresholds in $\max(\text{best},R_m)$.**
- **Stop at $R_m$.** If no pair beats $R_m$, the criterion is not violated and we only need to prove that. We do not need its exact worst value.
- **Stop at best.** Once a pair beats $R_m$, the search continues only until no remaining bound can beat the best value found.

## 6.5 Theorem 3: exact and instance-optimal

> **(Exactness.)** Algorithm 1 returns $v^*$ and a maximizer whenever $v^*>R_m$, and otherwise reports that no pair violates the criterion.
>
> **(Instance optimality.)** Any algorithm that sees the instance only through these bounds and exact evaluations, and is correct on every instance consistent with them, must evaluate every pair whose bound exceeds $\max(v^*,R_m)$. Algorithm 1 evaluates exactly these pairs, plus possibly pairs whose bound equals $\max(v^*,R_m)$.

**The optimality argument** is that of Fagin, Lotem and Naor's threshold algorithm. Suppose some algorithm skipped a pair $p$ whose bound exceeds $\max(v^*,R_m)$. Consider another instance with the same bounds and the same values everywhere except $v(p)$, which is set just below its bound. That instance is consistent with everything the algorithm saw, but its answer is different. So the skipping algorithm is wrong on it.

**Consequences.**
- **No algorithm built on these bounds can do better.** The only way to evaluate fewer pairs is to have tighter bounds. Theorem 1 says the weak bounds are already essentially tight.
- **The optimality is about information, not networks.** The adversarial instance in the argument need not come from a real network, so this is optimality relative to the bounds.
- **Variants.** Continuing while $t\ge\text{best}$ collects the full tie set of the criterion (needed for the exact minimum hitting set). Continuing while $t>R_m$ lists every violating pair.

## 6.6 ε is a work parameter, not a screening threshold

Every $\varepsilon\in(0,1)$ gives **valid** bounds, so every $\varepsilon$ gives the **same** answer. Only the work changes (Fig. 4):

- **Small ε.** Most pairs count as strong. The strong list is long, and the search walks through many caps.
- **Large ε.** The weak bounds loosen ($\omega$ grows), so more weak pairs are popped and evaluated.
- **In between.** The effort is lowest near $\varepsilon=0.01$–0.02, which is why 0.02 is the default.

The stored runs confirm this: for every $\varepsilon$ tested (0.01–0.3 thermal, 0.02–0.1 voltage), the worst values are identical to brute force.

## 6.7 The immunity test (eq. (8))

Before searching criterion $m$, check
$$|f_m| + \xi_m\max\Big(\sqrt{\tfrac{S_{(1)}^2+S_{(2)}^2}{1-\varepsilon}},\;\max_{p\in P_s}\sqrt{W_p}\Big)\le R_m ,$$
where $S_{(1)}, S_{(2)}$ are the two largest stresses. The left side bounds $|f^p_m|$ for every pair: weak pairs through the energy cap with $\lambda_{\min}(C)\ge1-\varepsilon$, and strong pairs through their own caps. If it holds, no pair can violate $m$ in either direction.

- **Radial and near-radial branches** (small $\xi_m$) are removed this way. A bridge has $\xi_m=0$: no outage elsewhere changes its DC flow, so it is immune whenever its base flow is within its rating.
- **Share removed.** About 5–30% of criteria disappear before any pair is touched.
- **The immune branches are almost exactly the bridges** (`immune_elements` in `paper1_linear_bounding_sets/results/results_*.json`, $\varepsilon=0.02$):

  | System | Immune branches ($\lambda=0.8$) | Bridges | Share of criteria removed |
  |---|---|---|---|
  | IEEE 118 | 10 | 9 | 5% |
  | ACTIVSg200 | 72 | 72 | 29% |
  | PEGASE 1354 | 562 | 561 | 28% |
  | PEGASE 2869 | 778 | 778 | 17% |

## 6.8 Proposition 2: an a priori work bound

For criterion $(m,\sigma)$:
- Let $\varphi^0=\sigma f_m/R_m$ and $a_o=\sigma\Delta^o_m/R_m$ (normalized single impacts).
- Suppose that (i) $(w_k+w_j)/R_m\le a_k+a_j+\varrho$ for every weak pair, (ii) $\varphi^0+a_o\le 1-\mu$ for every $o$, with $\mu>\varrho$, and (iii) $\sum_o a_o^2\le A^2$.

Then the search evaluates at most $N(N-1)/2$ weak pairs, with $N=\lfloor A^2/(\mu-\varrho)^2\rfloor$.

**Why.**
1. An evaluated weak pair has bound above 1: $\varphi^0+a_k+a_j+\varrho>1$.
2. With (ii), that forces both $a_k>\mu-\varrho$ and $a_j>\mu-\varrho$.
3. By (iii), at most $A^2/(\mu-\varrho)^2$ elements can have $a_o>\mu-\varrho$.

**Reading it.**
- **$\mu$ is the N-1 margin.** It measures how close branch $m$ comes to its rating under any single outage.
- **The bound grows as the margin shrinks.** With the choices in the paper, $N\le(2\xi_m\hat S/(\mu R_m))^2$. This does not depend on $|E|$ explicitly, which is why the reduction grows with system size.
- **It is loose.** It held for every criterion at $\varepsilon=0.1$ but is orders of magnitude above the actual work.
- **A tighter count is available before the search.** $N=|\{o:w_o>R_m-\sigma f_m-\max_o w_o\}|$, the elements whose score could still reach the rating together with the best partner. This is a median factor 6–80 above the actual work (`paper1_linear_bounding_sets/results/work_*_0.1.json`).

## 6.9 Search effort in the case studies (Sec. VIII-C, Fig. 3)

- **Evaluations.** The search needed 130–3,800 times fewer pair evaluations than brute force. The reduction grows with size (about 200 on IEEE 118, 2,200 on PEGASE 2869 at $\lambda=0.8$) and shrinks under stress (Fig. 3).
- **Evaluations per searched criterion.** About 40 on IEEE 118 and about 2,000 on PEGASE 2869.
- **Bound computations.** The search also computes $|E|$ scores plus one cap per strong pair for every criterion: $1.1\times10^6$ on IEEE 118 and $7.0\times10^8$ on PEGASE 2869. Compare these with the brute-force evaluation counts, $2.9\times10^6$ and $3.3\times10^{10}$. Bound computations are cheap scalar operations, but they are not free. This is why the wall-clock speedup is smaller than the evaluation ratio.
- **Wall clock.** On the two small systems the search is no faster than the vectorized brute force, because Python loop overhead dominates. It is 5×, 23× and 7–9× faster on PEGASE 1354, PEGASE 2869 and ACTIVSg2000.
- **Conservative counting.** Brute force gets both directions $\sigma=\pm1$ from one evaluation, while the search may evaluate a pair once per direction.

Notebook 06 draws the heap walk on a small example, runs Algorithm 1 with a full trace on an IEEE 118 criterion, and plots popped bounds against true values, the stopping threshold and the work against $\varepsilon$.
