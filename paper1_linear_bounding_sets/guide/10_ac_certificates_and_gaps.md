# 10. The AC equations: per-pair guarantees, the linear-vs-AC gap, and the route forward (Sec. VII, VIII-H, Discussion)

## 10.1 What is and is not claimed for AC

The search excludes pairs it never evaluates, and every exclusion rests on a bound that is exact **for a linear model**. Neither linear model bounds AC:
- the DC sets do not bound AC flows;
- the energy-model sets do not bound AC voltages.

Against AC, the sets are **strong, ordered candidate lists**. What exists for AC is a guarantee for each pair that **is** evaluated, which makes a candidate list exact for the pairs it contains.

## 10.2 The per-pair guarantee (eq. (14))

Let $x$ be the rectangular bus voltages and $F_p$ the AC mismatch map after pair $p$. Every component of $F_p$ is quadratic in $x$, so its second derivative $F_p''$ is **constant**. Start from a point $x_c$, for example the linear prediction:

- **Newton step.** $s=-J_p(x_c)^{-1}F_p(x_c)$, with length $\eta=\|s\|$.
- **Affine-covariant Lipschitz constant.** $\vartheta=\max_{\|\delta\|=1}\|J_p(x_c)^{-1}F_p''[\delta]\|$.
- **Kantorovich quantity.** $h=\vartheta\eta$.

> **Affine-covariant Newton–Kantorovich (Deuflhard 2004).** If $h\le\tfrac12$, then $F_p$ has a zero $x^*$ with
> $$\|x^*-x_c\|\le t^*=\frac{1-\sqrt{1-2h}}{\vartheta},\qquad \|x^*-(x_c+s)\|\le t^*-\eta .$$

**Why it works well here.**
- **The Lipschitz condition holds globally.** $F_p$ is exactly quadratic in rectangular coordinates.
- **$\vartheta$ has a computable bound.** $\vartheta\le\lambda_{\max}\big(\sum_aN_a^\top PN_a\big)^{1/2}$ with $P=J_p(x_c)^{-\top}J_p(x_c)^{-1}$ and $N_a$ the constant Hessian slices (`p6bound.nonlinear.ac.FastOmega`).
- **It is affine covariant.** The constant is measured in the Newton-step geometry $J^{-1}F''$, not in the raw max-norm. This is what makes it tight.

The radius bounds every bus voltage and, through the branch admittances, every branch apparent power. So a criterion's AC value is pinned to an interval.

**The classical max-norm version is vacuous.** On IEEE 118 its Lipschitz constant is $\ell=3{,}095$. On 200 random pairs the Kantorovich quantity had median 52, and only one pair fell below ½ (`paper1_linear_bounding_sets/results/ac_classic.json`).

## 10.3 The AC study (Sec. VIII-H): three findings

**Setup.**
- **Pairs.** Every non-islanding pair of IEEE 118 (15,502), solved with full AC at $\lambda=0.8$ and $1.0$.
- **Modelling.** Generators at fixed set points without reactive limits, constant-power loads, fixed taps.
- **Ratings.** MVA ratings from the same 1.25 rule applied to AC N-1 apparent power.

### Finding 1: the per-pair guarantee is applicable and tight

| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| Guarantee at the linear prediction | 7,118 pairs | 5,161 |
| Guarantee after 1–3 more Newton steps | the remaining 8,384 | 10,340 |
| No guarantee | 0 | 1 (lines 45–46 + 45–49; Newton also fails) |
| Guaranteed radius / actual error, median (max) | 1.017 (1.95) | 1.012 (1.98) |
| AC thermal \|S*\|: brute force = guarantees alone | 41 | 77 |
| AC low-voltage \|S*\|: brute force = guarantees alone | 12 | 22 |

The radius exceeds the actual error by 1–2% at the median and never by more than a factor of two. The guarantees alone, without knowing the AC solutions, reproduce the AC minimum sets. The cost is one Jacobian factorization per pair, as much as an AC solve. **The guarantee makes a list exact. It does not shorten the list.**

### Finding 2: for branch loadings, the DC worst pair is usually the AC worst pair

From `paper1_linear_bounding_sets/results/ac_dcguided.json` (DC) and `paper1_linear_bounding_sets/results/ethermal_118.json` (energy model):

| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| AC-violated MVA criteria | 67 | 136 |
| AC worst pair = **DC** rank 1 | **60** of 67 | **109** of 136 |
| AC worst pair within **DC** top 5 | 67 of 67 | 135 of 136 |
| AC worst pair = **energy-model** rank 1 | **59** of 67 | **98** of 136 |
| AC worst pair within **energy-model** top 5 | 65 of 67 | 131 of 136 |
| Worst DC rank of an AC worst pair | 5 | **168** |

**How to read "60 of 67 and 109 of 136" against "59 and 98".** These are two models compared against the **same** AC worst pairs. The first pair of numbers is the DC model, the second the energy model. They are not meant to add up. The DC model ranks the AC worst pair first slightly more often (60 vs 59, and 109 vs 98), so it remains the better thermal model.

**The single DC miss at rank 168.** It is an overload driven by **voltage depression**: low voltages raise the current for the same power, which the DC model cannot see. It is not driven by active-power redistribution.

**The understatement.** Where the DC worst pair differs from the AC worst pair, the AC loading **of the DC pair** can be up to 21% below the AC worst. The ratio is 0.79 at λ = 1.0, taking the better of the two flow directions (`dc_ratio_min` in `paper1_linear_bounding_sets/results/ac_summary_1.0.json`). This is the "can understate the AC worst loading by up to 21%" sentence. Ranking pairs by the absolute DC value instead, without separating the directions, gives a lower ratio of 0.73 (`paper1_linear_bounding_sets/results/ethermal_118.json`). The paper uses the per-direction figure.

### Finding 3: no linear voltage model bounds AC voltages; the energy model is closest (Table III)

| | Energy model | Power-mismatch linearization | Decoupled $B''$ |
|---|---|---|---|
| AC violations missed (λ = 0.8 / 1.0) | 3 / 3 | 1 / 9 | 11 / 15 |
| Total missed out of 53 | **6** | 10 | 26 |
| False flags (0.8 / 1.0) | 6 / 7 | 0 / 1 | 1 / 2 |
| AC worst at model rank 1 (0.8 / 1.0) | 20 / 23 | 20 / 24 | 18 / 19 |
| Correlation of ΔV with AC (0.8 / 1.0) | 0.980 / 0.967 | 0.985 / 0.975 | 0.836 / 0.769 |
| A priori bound (Theorem 5) | **yes** | no | yes, with η terms |

- **The energy model errs conservatively.** It has more false flags and fewer misses.
- **Its misses have two causes.** Half involve the loss of the transformer from bus 5 to bus 8, a strongly nonlinear response that also defeats the power-mismatch linearization. The rest are understated overvoltages.
- **The decoupled model is far worse.** It omits the reactive losses of the redistributed active power.

**The near-collapse pair: lines 45–46 + 45–49.**

| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| AC drop at bus 45 | 0.216 p.u. | no AC solution |
| Energy-model drop | 0.357 | 0.61 |
| Power-mismatch linearization drop | 0.079 | — |
| Decoupled model drop | 0.006 | — |
| Energy-model coupling $c_{kj}$ | 0.85 | 0.87 (the largest in the system) |

The energy model **overstates** the one pair that the traditional linear models understate most. Its coupling is the largest in the system, which flags it a priori.

## 10.4 The open gaps (Sec. VII)

1. **No AC exclusion.** A uniform remainder of the form of Proposition 1 for AC would need a bound on the AC Jacobian under a rank-two outage, made from single-outage quantities. The energy model has this structure only for one Newton step from the base. The AC remainder beyond that step has no such bound.
2. **No link between the linear and AC values** for a pair that is not evaluated. Empirically the gap is small for DC flows, the energy model and the power-mismatch linearization, and large for the decoupled model.
3. **Large deviations and collapse.** Pairs far from the base, including those with no AC solution, are the ones a base-point linearization understates most. A guarantee for them needs a bound on the solution set over a region, not at a point.
4. **Cost.** The guarantee needs one factorization per pair. It makes a candidate list exact but does not reduce the number of AC solves.
5. **Discrete controls.** Generator reactive limits, tap changers and switched shunts change $F_p$. Each switching state needs its own guarantee. The AC study ignored reactive limits, which probably flatters the voltage results.

## 10.5 The recommended route (Discussion)

**Write the AC value of a pair as its energy-model value plus a remainder.** The network part of $\mathcal W$ is exactly quadratic, so the remainder comes **only** from the bus-local load and voltage-control terms: the $P_i\theta_i$, $Q_i\ln|V_i|$ and PV-constraint terms, which are not quadratic. A bound on that remainder in the pair quantities $(c_{kj}, s, \gamma)$ would let Algorithm 1 **exclude** AC pairs, with the per-pair guarantee (14) certifying the rest.

**The remainder check** (`paper1_linear_bounding_sets/results/remainder_check_118.json`, notebook 09). This measures how well a priori quantities predict the worst-bus AC-minus-model error.

| Indicator | Spearman rank correlation, λ = 0.8 / 1.0 |
|---|---|
| $c_{kj}$ alone | 0.15 / 0.16 |
| $\lVert s\rVert/\mu$ ($\mu$ = smallest eigenvalue magnitude of $C$), a priori | **0.45 / 0.49** |
| Predicted step size (needs the pair solve) | 0.56 / 0.58 |

- **By decile of the proxy.** The median error rises from $3\times10^{-4}$ to $5\times10^{-3}$ p.u. (λ = 0.8) and to $8\times10^{-3}$ p.u. (λ = 1.0).
- **The near-collapse pair** ranks 9th and 7th of 15,502 by the proxy.
- **An envelope** err ≤ $a(\|s\|/\mu)^2$ with $a\approx0.18$ covers every pair but is about 30× loose at the median. A uniform bound in these quantities alone would be loose, so the bus exposures $\gamma_o$ are probably needed as well.

**Why not fit AC brute-force results instead?** A ranking fitted to AC brute force can order verification, but it **cannot certify the pairs it skips**. For a documented rationale under planning standards (TPL-001 R3.4), every skipped pair needs a proven reason. The linear-basis-plus-remainder route keeps that property. A fitted model does not.
