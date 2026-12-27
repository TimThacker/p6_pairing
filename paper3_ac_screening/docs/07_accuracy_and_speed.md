# 07 · Accuracy and speed: the two ends of the AC screening test

The AC screening test can run at two ends of a trade:
- **tight**: the most accurate test the method offers;
- **fast**: the setting the end-to-end runs use.

Both are rigorous: a pair is excluded only with a proof, at either end. They differ in how many safe pairs they manage to prove, and in what that costs. This guide explains:
- what the test proves;
- which parts of its conservatism are inherent and which are traded for speed;
- every device that makes it faster, and what each costs in accuracy;
- the measured trade on several networks;
- the rule that picks between them.

Code: `p6bound.nonlinear.apriori.APriori(..., profile="tight" | "fast")`, with `"fast"` the default. The history of each device is in [`part_h9_speedups.md`](../../paper3_ac_screening/notes/part_h9_speedups.md) and [`06_screening_speed.md`](06_screening_speed.md).

## 1. What the test proves

For a pair `p = (k, j)` the direct test (Proposition F7, [`part_f_ac_exact_search.md`](../../paper3_ac_screening/notes/part_f_ac_exact_search.md)) has four ingredients, each a rigorous upper bound:
- `a ≥ |y^L_p|`, the size of the pair's linear step (the change a linearization predicts);
- `G ≥ |E J_p⁻¹|` entrywise, the post-outage sensitivity (Woodbury on the base inverse);
- `R̂_B(t) ≥` the second-order remainder of the AC equations, valid for every state with `|y| ≤ t ≤ B` (interval Hessian majorants on the box `B`);
- floating-point rounding, bounded in every product (Theorem C5).

**Lemma.** If a box `t ≤ B` satisfies `up(a + G R̂_B(t)) < t` strictly in every component, then:
- the post-contingency AC solution exists in the box and is unique there;
- `|y − y^L_p| ≤ G R̂_B(t)`.

The pair is excluded only when every PQ voltage interval implied by that bound lies inside the band.

Nothing in the speed settings touches this statement. The settings decide two things only:
- how tight the four bounds are;
- how hard the test searches for a box `t` that passes.

So the speed settings change **which** safe pairs get proved, never whether a proof is valid. A pair that is not proved is solved by Newton, as brute force would solve it, so the study's answer (which contingencies need study, the minimum bounding set) is the same at either end. Every run checks this against brute force (`unsafe_exclusions`), and it has been 0 in every run at both ends.

## 2. Where the conservatism comes from

Some of it is **inherent**: it is there in the tightest setting too.
- **Interval majorants.** The curvature bound `R̂_B` takes the worst case of every second derivative over the whole box, per component.
- **Absolute values.** `G` bounds the magnitude of each sensitivity, so signs that would cancel in the true response are added.
- **The componentwise box.** The proof needs one box that contains the solution in every coordinate at once.
- **Rounding.** Every product carries a proved rounding bound, small but never zero.

Because of these, the tight end still cannot prove every safe pair. "Perfect screening" in the sense of *every* safe pair proved is not reachable with this kind of proof. The tight profile is the most this method proves; the pairs it leaves are solved with Newton.

The rest is **adjustable**. These are the speed devices of §4: a looser bound, or a shorter search, in exchange for time.

## 3. The two profiles

| Setting | `"tight"` (accuracy end) | `"fast"` (default) |
|---|---|---|
| Exact cancellation in `G = |M0 + F N⁻¹ W|` | the whole operator, for every network | the whole operator while `nc × nvar ≤ 2e5`, else a 64 × 128 block around the outage, triangle inequality elsewhere |
| Picard search tolerance (when to stop searching for the box) | 1e-6 | 3e-2 |
| Power steps for the inflation direction | 12 | 2 (after trying the last Picard step) |
| Box rounds per pair | 8 | 5 |
| Everything else (§4, rows marked "same quantity" or "search") | the same | the same |

How to run either end:
- *in code:* `APriori(p, profile="tight")`;
- *end to end against brute force:* `h9_endtoend.py <case> pipes=direct ap=profile:tight`;
- *a single setting:* `ap=whole_max:1e6` changes only the size up to which the whole operator is kept.

**Memory at the tight end.** The tight profile keeps the whole `nc × nvar` operator per pair (12 million entries, about 100 MB, on PEGASE 1354), so on large networks it runs one pair at a time.

## 4. Every device that makes the test faster

The kinds, as in [`06_screening_speed.md`](06_screening_speed.md) §4:
- **search:** changes only how a box is proposed. It can make a provable pair fail, never an unprovable one pass.
- **same quantity:** the same bound evaluated differently, agreeing to rounding.
- **looser bound:** a new rigorous upper bound that is cheaper and somewhat larger.

Only the last two rows of the table differ between the profiles. The rest are in both.

| Device | Where | Kind | Accuracy cost (measured) | Speed gain (measured) | In "tight"? |
|---|---|---|---|---|---|
| `rhat` by 3 × 3 blocks, six coefficients each; box coefficients batched | H.9 #4–6 | same quantity | none (equal to 1e-15) | `rhat` about 4× faster | yes |
| Second dense product (`exc0 V`) from `|M0| V` plus a rank-one term | H.9 #8 | looser bound | negligible (`gamma_32` of the product) | one dense product per application instead of two | yes |
| Dense product in float32 on rounded-up inputs | H.9 #9 | looser bound | at most 0.03% | 2× on the product | yes |
| Pair's linear step from per-element tables | H.9 #10 | looser bound | radii equal to 1e-7 | three dense products fewer per pair | yes |
| Single fixed points through the factored operator, in batches | H.15 | looser bound (single bounds) | single bounds median 1.001× | setup 2.5× faster on PEGASE | yes (with the whole operator) |
| Strict check of a single only where its iteration converged | H.15 | same quantity (a non-converged element cannot count) | none | most of the H.15 setup gain | yes |
| Pair box and Picard start from the two single fixed points | H.16 | search | none measured (proves slightly more) | 6.4 → 4.9 applications per pair | yes |
| Picard step first as the inflation direction | H.9 #2, H.15 | search | none measured | about 34 → 7 applications per pair (with the tolerance) | yes |
| **Exact cancellation on a 64 × 128 block** above `nc × nvar = 2e5` | H.5 | looser bound | up to 2% on the bound; 0.1 points of coverage on PEGASE 1354, 1.4 on ACTIVSg200 (if it were above the limit), 2.0 on ACTIVSg2000 at λ 1.2 | 4× on PEGASE; tight is 10× slower per pair there | **no** |
| **Search tolerance 3e-2, 2 power steps, 5 rounds** | H.9 #1–3 | search | 0–0.1 points (2 pairs of 677 on IEEE 30) | most of H.9's 34 → 7 applications per pair | **no** |

## 5. The measured trade

The end-to-end runs (`h9_endtoend.py pipes=direct`, one core per run, four runs at a time, so compare within a network) count every second: setup, the test, and Newton on what is left, against Newton on every contingency.

| Network | Fast: share proved, test per pair, speed-up | Tight: share proved, test per pair, speed-up |
|---|---|---|
| IEEE 39 | 26.2%, 0.6 ms, 1.23× | 27.1%, 1.0 ms, 1.22× |
| IEEE 118 | 83.20%, 1.8 ms, 2.94× | 83.31%, 2.6 ms, 2.48× |
| ACTIVSg200 | 55.8%, 3.1 ms, 1.38× | 57.3%, 6.4 ms, 1.06× |
| PEGASE 1354, 40 elements (780 pairs) | 80.5%, 14 ms, 0.76× (projected full network 1.31×) | 80.6%, 138 ms, 0.17× (projected 0.19×) |

Unsafe exclusions are 0 in every run. Newton costs 10–25 ms per pair on these networks. So:
- the tight end proves 0.1–1.5 points more pairs;
- it costs 1.4–10× the test time;
- it is never faster overall.

The fast profile was also run with each fast-only device undone, one at a time:

| Device undone | Effect |
|---|---|
| Whole operator up to 1e6 entries | ACTIVSg200: 55.8% → 57.2% proved, but 1.38× → 1.23× overall |
| A second pass at the tight search settings, for pairs the first pass did not prove | +0.1–0.4 points, slightly slower overall |

Neither pays. Results: `paper3_ac_screening/results/h9_endtoend_<case>_1.0_h17_<variant>.json`.

## 6. The rule that picks a setting

The goal is the whole study's wall clock with zero unsafe exclusions. Coverage is a means to that, not the goal. A device is worth keeping when the test time it saves exceeds the Newton time of the pairs it stops proving:

```
keep  ⇔  (test time saved per pair) > (share of pairs no longer proved) × (Newton time per pair)
```

Two examples:
- *PEGASE 1354:* the 64 × 128 block saves about 120 ms per pair and loses 0.1% of pairs, about 0.03 ms of Newton per pair. Keep.
- *ACTIVSg200:* the whole operator instead of the block would cost 1.5 ms per pair to win 1.4% of pairs, about 0.2 ms of Newton. Keep the block.

The rule is the same on every network. It is applied by measurement on a set of networks, then validated on networks that were not used to choose (§7).

When would the tight end pay? Only when a Newton solve costs much more than the test does: very slow power-flow solves, or a study that must prove every pair it can and has time to spare. Then `profile="tight"` is the setting.

## 7. How a speed change is validated

Each change must pass two checks before it is kept:
1. **End to end** (`h9_endtoend.py`) on IEEE 39, IEEE 118, ACTIVSg200 and a PEGASE 1354 sample: faster overall, with 0 unsafe exclusions.
2. **The generality sweep** (`g6_soundness.py`, 11 networks × 7 operating cells, scripts in [`05_reproducing.md`](05_reproducing.md)): 0 violations in the Newton checks of screened-out pairs on every network.

The sweep also reports coverage per cell.
- *What it is for:* with the rule of §6, coverage is reported, not required. A drop is acceptable when the end-to-end time improves.
- *Networks that chose the settings:* IEEE 30, ACTIVSg200, IEEE 300 and PEGASE 1354 were used to choose the settings, so the other seven are the held-out check.

**The fast profile on all 11 networks** (2026-12-01; `paper3_ac_screening/results/g6_soundness_<case>..._h17.json`, against
the stored sweep results, most of them from before H.9):

| Network | Used to choose settings? | Coverage change per cell | Newton checks | Violations | Worst error / bound | Sweep time |
|---|---|---|---|---|---|---|
| IEEE 24 | no | −0.30 to +0.61 pts | 1,050 | 0 | 0.93 | 43 → 25 s |
| IEEE 30 | yes | −0.89 to −0.30 | 1,050 | 0 | 0.88 | 51 → 29 s |
| IEEE 39 | no | −0.89 to +0.53 | 898 | 0 | 0.82 | 49 → 25 s |
| IEEE 57 | no | −0.30 to +0.03 | 1,050 | 0 | 0.93 | 216 → 52 s |
| PEGASE 89 | no | −0.02 to +2.10 | 1,050 | 0 | 0.93 | 692 → 192 s |
| IEEE 118 | no | −0.05 to +0.08 | 1,050 | 0 | 0.98 | 364 → 214 s |
| ACTIVSg200 | yes | −2.37 to −1.10 | 1,050 | 0 | 0.81 | 1,273 → 262 s |
| IEEE 300 | yes | −1.35 to −0.40 | 900 | 0 | 0.94 | 2,490 → 305 s |
| PEGASE 1354 (direct test alone) | yes | +0.02 to +1.45 | 1,050 | 0 | 0.99 | 2,157 → 1,069 s |
| ACTIVSg2000 | no | −2.10 to 0 | 600 | 0 | 0.93 | 8,096 → 3,173 s |
| PEGASE 2869 (direct test alone) | no | 0 to +0.68 | 1,050 | 0 | 0.99 | 5,538 → 3,339 s |

- *Soundness:* 0 violations in 10,798 Newton checks of screened-out pairs, with the worst ratio of the true error to
  the proved bound at 0.99.
- *Coverage:*
  - the losses (up to 2.4 points, on ACTIVSg200, ACTIVSg2000 and IEEE 300) are the fast-only devices of §4,
    mostly the 64 × 128 block (H.5) and the search settings (H.9);
  - the gains come from H.16's start from the singles.
- *The tight end* wins the losses back, at the cost shown in §5.


## 8. What was tried and dropped (H.17)

| Tried | What happened | Why dropped |
|---|---|---|
| A ladder of blocks (64 × 128, then 256 × 512, then 1024 × 2048) for the pairs that fail | Coverage back to the tight end's | It multiplies the test time by 2–8 where many pairs fail (IEEE 300: 13 → 106 s, about 10 ms per failing pair, 2% of them proved; ACTIVSg2000 at λ 1.2: 4.5×; PEGASE 1354: 1.85×) |
| Escalating only "near" pairs (iteration ended inside the box) | No help | The pairs a larger block proves mostly left every box at the small block (1 of 49 on IEEE 300 was near) |
| A one-shot check at the singles' sum | About half the pairs pass in up to three checks | No cheaper than one warm Picard step; the singles' sum is 4–5% short of the pair's fixed point |
| `|M0| V` from an exact core of `V` plus a tail bound (row sums, or per-cluster maxima on spectral clusters of the bus graph) | No coverage lost on IEEE 118 with a 16-entry core; on PEGASE 1354 it needs about 512 entries (row sums) or loses 10–20 points (clusters, 32–64 entries) | And at PEGASE's size the gathered core is no faster than the float32 dense product (0.29 against 0.24 ms per row) |
