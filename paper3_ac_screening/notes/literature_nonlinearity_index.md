# Prior work: a network-level nonlinearity measure for steady-state contingency analysis

*Outcome (2026-11-27).* Part G settled on the **outage contraction factor** `s_o` (the contraction factor of the post-outage fixed-point test, Theorem C3), not a general "nonlinearity index": that name is already used for other quantities (Dobson's normal-form index I2 in power-system dynamics, Junkins' index in astrodynamics). The p6-bounding docs now say "screening test" and "screened out" where this survey says "certificate" and "certified" (`p6-bounding/docs/terminology.md`). The survey keeps its original wording for the work of others.

Search of 2026-11-25: about 15 web queries, abstracts and excerpts only. No full texts were read. Treat "nobody has done X" as "not found in this search".

## Question

Has anyone defined a network-level measure of power-flow nonlinearity (the AC solution's deviation from a linear model), especially one that is certified and tied to contingencies? Is there something better than what we have (outage-indexed contraction factors, C4 lightness, certified remainder bounds)?

## Closest prior work

| Line of work | What it measures | Certified? | Outages? | Relation to ours |
|---|---|---|---|---|
| Normal-form nonlinearity indices (IEEE task force, Sanchez-Gasca, Vittal et al., TPWRS 2005; Dobson) | Second-order modal interaction in small-signal dynamics | No | No | Dynamic, not steady state. Dobson showed these indices depend on coordinates. **The same critique applies to our edge-coordinate quantities.** |
| Volterra nonlinearity index (SINDy, IBR grids, 2023) | Nonlinearity of grid dynamics, data-driven | No | No | Dynamic, data-driven |
| Power flow manifold geometry (NREL, TPWRS) | Scalar curvature and the second fundamental form quantify linear-approximation quality; error bounds for linearization | Bounds, local | No | **Closest concept.** Coordinate-free (geometric). Pointwise, not over outage-induced jumps |
| Second-order sensitivities / adaptive and conservative linearizations (Molzahn group, 2024–25) | Curvature over operating ranges, directions of largest curvature | No (sample-based) | No | Empirical counterpart of our remainder |
| Worst-case DC error (Dvijotham & Molzahn, CDC 2016) | Max of AC−DC error over an injection ball, via the QC relaxation | Yes (relaxation) | No | **Closest certified DC–AC gap.** Injection uncertainty, not topology change. One optimization per bus/line |
| Admittance concentration inequalities (Talkington et al., arXiv 2510.17798) | DC / LinDistFlow error under random line parameters | Probabilistic | Parameter uncertainty | Scaling laws, network-level |
| Solvability certificates: Bolognani & Zampieri (TPWRS 2016), Simpson-Porco, Wang et al., Dvijotham–Turitsyn, Nguyen–Dvijotham–Turitsyn (Brouwer), Lee et al. (convex restriction), Yu–Nguyen–Turitsyn (Banach/Kantorovich) | Existence and uniqueness regions; Bolognani–Zampieri bounds the linear-approximation error by grid parameters | Yes | Mostly no (injections) | Same mathematics as our C2–C4 (fixed-point / Kantorovich), applied to injection changes, not to outages |
| Dörfler–Chertkov–Bullo sync condition (PNAS 2013), Jafarpour–Bullo (2018) | Scalar `||B^T L^† p||_inf < 1`: the angle stress of the DC solution | Yes (lossless) | No | A cheap network-level scalar. Natural baseline index |
| Bounding for contingency screening: Brandwajn (1988 linear; 1989 "complete bounding" AC, FDLF-based); Kaplunovich–Turitsyn (TPWRS 2016, certified N-2, DC, Polish 5M → 6,128 pairs) | Exclusion of outages by bounds | DC: yes. AC: heuristic | Yes | Direct predecessors of Aim 1a. No certified AC N-1-1 version found |
| DC accuracy studies: Stott–Jardim–Alsaç (DC revisited), Overbye 2004, Purchala 2005, Van Hertem 2006, TNSE 2017 AC vs DC cascades | Empirical DC error, including outages | No | Yes | Motivation: DC is often worse than assumed |
| Statistical/audited screening (e.g. arXiv 2607.13221) | Miss rate | Probabilistic | Yes | Weaker guarantee than ours |

arXiv 2610.12606 ("Minimum Bounding Sets for N-1-1 Branch Contingencies Under Thermal and Voltage Limits in Linear Network Models") came up in the searches. Its title matches our J1, so it appears to be that paper.

## Assessment

- **Gap.** No work found defines a nonlinearity index that is (i) indexed by outage or outage pair, (ii) certified, and (iii) used to predict the size or cost of a certified contingency set. The pieces exist separately: geometric curvature, certified DC error over injections, solvability certificates over injections, and certified DC N-2 screening.
- **What ours adds.** The single-outage contraction factor and the per-pair remainder bound are Kantorovich/Banach-type constants for a *topology change*. The certificate is rounding-rigorous. On four networks the contraction factor's distribution already predicts a priori coverage (extensions plan Sec. 4.5).
- **What is better elsewhere, or a must-answer:**
  1. *Invariance* (Dobson's critique). Our quantities live in edge coordinates with a cap box. A network-level index should be defined invariantly, for example as a ratio of the certified remainder to the linear deviation in physical units, or via the NREL curvature. We should compare against both.
  2. *Certified DC–AC gap.* Dvijotham–Molzahn get worst-case DC error from a relaxation. Adapted to outages, it is a competitor or complement to our remainder bound for thermal criteria.
  3. *Cheap scalar baseline.* The Dörfler-type stress `||B^T L^† p||_inf`, evaluated per outage, is a one-line index that any proposed index has to beat as a predictor.
- **Next steps (proposed):** read the NREL geometry, Dvijotham–Molzahn and Bolognani–Zampieri papers in full. Define the index candidates (ours, curvature, DC stress, empirical AC−linear gap). Then test how well each predicts screening savings across the networks × operating-points benchmark.

## Sources

- [Dvijotham & Molzahn, Error bounds on the DC power flow approximation (CDC 2016)](https://molzahn.github.io/pubs/dvijotham_molzahn-cdc2016.pdf)
- [Power Flow Geometry and Approximation (NREL / OSTI)](https://www.osti.gov/biblio/3011880)
- [Adaptive Power Flow Approximations with Second-Order Sensitivity Insights](https://arxiv.org/html/2404.04391v2)
- [Sample-Based Piecewise Linear Power Flow](https://arxiv.org/html/2501.13825v2)
- [Admittance Matrix Concentration Inequalities (Talkington et al.)](https://arxiv.org/html/2510.17798)
- [Bolognani & Zampieri, existence and linear approximation of the power flow solution](https://arxiv.org/abs/1403.5031)
- [Nguyen, Dvijotham, Turitsyn, Constructing convex inner approximations of steady-state security regions](https://arxiv.org/pdf/1708.06845.pdf)
- [Lee et al., Convex restriction of power flow feasibility sets](https://arxiv.org/pdf/1803.00818)
- [Simpson-Porco, A theory of solvability for lossless power flow equations](https://arxiv.org/pdf/1701.02045)
- [Yu, Nguyen, Turitsyn, Simple certificate for power distribution network security assessment](https://dspace.mit.edu/handle/1721.1/113748)
- [Dörfler, Chertkov, Bullo, Synchronization in complex oscillator networks and smart grids](https://arxiv.org/abs/1208.0045v1)
- [Jafarpour & Bullo, sync condition](https://arxiv.org/pdf/1711.03711v2)
- [Kaplunovich & Turitsyn, Fast and reliable screening of N-2 contingencies](https://www.mit.edu/~turitsyn/assets/pubs/Kaplunovich2016bf.pdf)
- [Brandwajn & Lauby, Complete bounding method for AC contingency screening](https://typeset.io/papers/complete-bounding-method-for-ac-contingency-screening-2uayyhi1s7)
- [Sanchez-Gasca et al., inclusion of higher order terms for small-signal analysis](https://typeset.io/pdf/inclusion-of-higher-order-terms-for-small-signal-modal-2iome9rcvg.pdf)
- [Dobson, normal-form index invariance (preprint)](https://documents.pserc.wisc.edu/documents/publications/papers/2003_general_publications/dobsonps04preprint.pdf)
- [SINDy / Volterra nonlinearity index for IBR grids](https://www.researchgate.net/publication/377903983_On_SINDy_Approach_to_Measure-Based_Detection_of_Nonlinear_Energy_Flows_in_Power_Grids_with_High_Penetration_Inverter-Based_Renewables)
- [Stott, Jardim, Alsaç, DC power flow revisited (copy)](https://www.scribd.com/document/155332161/Dc-Power-Flow)
- [Overbye et al., AC vs DC for LMPs (HICSS 2004)](https://overbye.engr.tamu.edu/wp-content/uploads/sites/146/2023/03/OverbyeHICSS2004.pdf)
- [AC vs DC cascading failures (IEEE TNSE 2017)](https://www.nas.ewi.tudelft.nl/people/Piet/papers/IEEE_TNSE2017_Cascading_failures_AC_DC.pdf)
- [Audited selective verification for N-1 screening](https://arxiv.org/html/2607.13221)
- [arXiv 2610.12606, Minimum bounding sets for N-1-1 branch contingencies](https://arxiv.org/pdf/2610.12606)

## Full-text findings (2026-11-25)

The three closest papers (Bolognani–Zampieri, Dvijotham–Molzahn, Goodwin–Maack–Sigler) are summarized from their full text in `paper3_ac_screening/notes/part_g_nonlinearity_index.md` (G.1), together with the index candidates and the test plan. In short:
- **Bolognani–Zampieri.** The scalar `||Z||* ||s|| / V0^2` is a certified, closed-form index, conservative and tested on distribution only.
- **Dvijotham–Molzahn.** It certifies the forward map (injection error at equal angles), and the authors leave the planning-relevant inverse map open. 75 min on IEEE 118, no outages.
- **The NREL geometry paper.** Its estimates are local and uncertified. It names outages (branch-parameter changes) as open future work.
- **Gap.** None of the three is indexed by outage.
