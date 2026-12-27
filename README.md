# N-1-1 (P6) contingency analysis: code, data and findings

This repository holds the code, result files and research findings behind three papers by Timothy N. Thacker on
NERC TPL-001 category P6: the loss of one element, system adjustment, then the loss of a second.

| Folder | Paper | arXiv |
|---|---|---|
| [`paper1_linear_bounding_sets/`](paper1_linear_bounding_sets/) | *Minimum Bounding Sets for N-1-1 Branch Contingencies Under Thermal and Voltage Limits in Linear Network Models* | [2610.12606](https://arxiv.org/abs/2610.12606) |
| [`paper2_beyond_branches/`](paper2_beyond_branches/) | *N-1-1 Bounding Sets Beyond Branches in Linear Network Models: Injection Elements, Adjustment, and Corrective Redispatch* | [2612.08531](https://arxiv.org/abs/2612.08531) |
| [`paper3_ac_screening/`](paper3_ac_screening/) | *Certified AC N-1-1 Contingency Screening Using Guaranteed Bounds on the Error of the Linear Prediction* | [2612.13377](https://arxiv.org/abs/2612.13377) |

Each paper folder has a README that maps the paper to its scripts, results and notes. The library code is shared
by the three papers and is in [`src/p6bound/`](src/p6bound/):

| Package | Holds | Used by |
|---|---|---|
| `p6bound.linear` | DC and energy models, bounds, best-first search; injection elements, adjustment, corrective SC-OPF | 1, 2 |
| `p6bound.nonlinear` | AC model, screening tests, rounding bounds, AC redispatch, AC-exact search, reactive limits | 1 (AC gap), 3 |
| `p6bound.common` | case loading, toy networks, breaker topology, access to stored results | all |

## Setup

Python 3.10 or later, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                      # add --extra activsg2000 to read case_ACTIVSg2000.m
uv run pytest                # tests of all three papers
```

Run every script from the repository root.

## Data

All test systems are public cases from pandapower and MATPOWER. No utility or CEII data is used.
ACTIVSg2000 is not bundled: download `case_ACTIVSg2000.m` from the MATPOWER repository. The stored AC solutions of
every pair (`ac_ref_*.npz`) are not bundled either; [`paper3_ac_screening/docs/05_reproducing.md`](paper3_ac_screening/docs/05_reproducing.md)
gives the commands that remake them.

Run times in the result files are from one desktop and will differ on other machines.

[`docs/terminology.md`](docs/terminology.md) lists the terms used across the three papers.

## License

The code, data and notes are released under the [MIT License](LICENSE). The test systems come from pandapower and
MATPOWER and keep their own terms.
