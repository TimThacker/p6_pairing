# Terminology

The extension documents use the vocabulary of contingency screening and of guaranteed (interval) bounds. Older notes, commit messages, and the code's identifiers use an earlier vocabulary built on "certificate". This table maps one to the other. The code was not renamed (`certify`, `cert_ok`, `certscrd`, `test_*_certified`), so stored results and tests keep working.

## Screening a pair

| Term used now | Meaning | Earlier term (and code name) |
|---|---|---|
| **screening test** (or bound test) | A sufficient condition, checked without solving the pair's AC power flow, under which a pair provably cannot violate any criterion. Examples: Theorems C2′–C4, the a priori scan F1–F6, the direct pair test F7. | certificate |
| **screen out** a pair | The test proves the pair cannot violate any criterion, so it is excluded from evaluation. | certify (`certify`) |
| **screened-out pair** | A pair excluded this way. | certified pair (`cert`, `ok`) |
| **remaining pair** (not screened out) | The test fails. The pair is evaluated (a rigorous AC enclosure of its post-outage state), and nothing is claimed about it before that. | uncertified pair |
| **screened-out share** (or coverage) | The share of pairs the test excludes. | coverage, certified share |
| **self-screening element** | An element whose single-outage quantities are small enough for the a priori test (C4) to pass with most partners. | light element |
| **self-screening pair** | A pair of two self-screening elements. It is a candidate for the a priori test, not yet screened out. | light–light pair |
| **non-self-screening element** | The opposite: an element whose pairs go to the per-pair tiers. | heavy element |
| **enclosed** (a pair, by the tiers C2′–C3) | The pair's AC solution is rigorously enclosed. In Part C a pair is screened out once it is enclosed and every criterion's interval is within limits. | certified (Part C) |
| **guaranteed** screening | Screening in which every exclusion is proved, including the floating-point rounding (Theorem C5). | certified screening |

## Bounds and enclosures

| Term used now | Meaning | Earlier term |
|---|---|---|
| **rigorous enclosure** | A box proved to contain an AC solution (with existence, and uniqueness where stated), including rounding. | certified enclosure |
| **guaranteed bound** | A bound proved to hold, not estimated. | certified bound |
| **rounding-rigorous** (kept) | Every floating-point error enters the bound (Lemmas R1–R2, Theorem C5). | — |

## Corrective redispatch (Parts D, E)

| Term used now | Meaning | Earlier term |
|---|---|---|
| **proven-secure control** | A redispatch with a proof (Theorem D1, or the inner LP of Proposition E1) that every scenario has an AC solution within limits. | certified control |
| **guaranteed upper bound**, **guaranteed cost** (of the AC redispatch) | The cost of a proven-secure control. | certified upper bound, certified cost |
| **lower bound** | A cost below which no AC-secure control exists (outer LP, relaxation, Proposition E2). These were always called lower bounds. | — |
| **guaranteed AC bracket** | The pair (lower bound, guaranteed upper bound); its gap is `(UB − LB) / UB`. | certified AC bracket |
| **infeasibility proof** (Farkas) | A dual vector proving a relaxation infeasible, so the first contingency is insecure (Theorems D2–D3). | Farkas certificate |
| **optimality proof** (LP duality) | Primal and dual feasibility with equal objectives (E.3). | duality certificate, optimality certificate |
| **certified-sensitivity SCRD** (E.10c) is now **guaranteed-sensitivity SCRD** | AC sensitivities whose remainders hold uniformly over the control set. The module is still `certscrd`. | certified-sensitivity SCRD |

## Part G

| Term used now | Meaning | Earlier term |
|---|---|---|
| **outage contraction factor** `s_o` | The contraction factor of the post-outage fixed-point test (Theorem C3) for outage `o`. It is the spectral radius of the remainder operator around the linear prediction, computed without an AC solve. Below 1 the enclosure exists; near 0 the linear model is nearly exact. Network summaries are its quantiles. | nonlinearity index, single-outage contraction |
