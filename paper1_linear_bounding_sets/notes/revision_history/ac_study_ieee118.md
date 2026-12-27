# AC N-1-1 study on IEEE 118: findings (Oct. 1, 2026)

Copied from the project note `ac_study_ieee118.md`.

## Setup
- **Pairs.** All 15,502 non-islanding pairs were solved with full AC (pandapower case118).
- **Loading.** Loads and generation were scaled by λ ∈ {0.8, 1.0}.
- **Modelling.** PV buses had no Q limits, loads were constant power, and taps were fixed.
- **Criteria.**
  - Ratings: 1.25 · max(AC N-1 maximum at λ = 1, 25th percentile).
  - Voltage: |V| ≥ 0.95 at PQ buses.

## Certificate
The certificate is the affine-covariant Newton–Kantorovich theorem (Deuflhard), in the 2-norm, with

ω = √(λmax(Σ_a N_aᵀ J⁻ᵀ J⁻¹ N_a)).

- This ω is exact for a quadratic F.
- Each pair is certified at the linear prediction, or after a few Newton steps.
- Intervals are taken at x_c + s, with radius t* − η.

| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| Certified at x0 / after 1–3 steps / not certified | 7,118 / 8,384 / 0 | 5,161 / 10,340 / 1 (lines 45-46 + 45-49; Newton also fails) |
| t* / actual error, median (max) | 1.017 (1.95) | 1.012 (1.98) |
| Violated MVA criteria | 67 | 136 |
| AC S*_T: brute force = certificates only | 41 | 77 |
| AC S*_V (0.95 p.u.): brute force = certificates only | 12 | 22 |
| DC worst pair = AC worst | 60/67 | 109/136 |

## Classical max-norm Kantorovich test
- **Constants.** ℓ = 3,095 and median β = 7.1.
- **Result.** On 200 pairs the median h was 52, and only 1 pair was certified.
- **Conclusion.** The uniform remainder as stated is vacuous on IEEE 118.

## Note on the "DC worst = AC worst" row
An earlier version of this note listed 61/67 and 114/136. Those counts took the better of the two flow directions. The paper uses the per-criterion counts in `paper1_linear_bounding_sets/results/ac_dcguided.json`: 60/67 and 109/136.
