# Paper 3: guaranteed AC N-1-1 screening

*Certified AC N-1-1 Contingency Screening Using Guaranteed Bounds on the Error of the Linear Prediction.*
[arXiv:2612.13377](https://arxiv.org/abs/2612.13377)

In file names and notes the topics are Part C (current-injection and polar screening tests, rounding), Part D (AC
N-1-1 with redispatch), Part F (the AC-exact search), Part G (generality and generator reactive limits) and Part H
(run time, breaker-to-breaker sections).

| Folder | Holds |
|---|---|
| [`scripts/`](scripts/) | One script per study; the first letter is the part |
| [`results/`](results/) | What the scripts wrote |
| [`make_figs.py`](make_figs.py), [`figures/`](figures/) | The paper's figures, from the stored results: `uv run python paper3_ac_screening/make_figs.py` |
| [`docs/`](docs/) | Guides to Parts [C and D](docs/01_parts_C_D.md), [F and G](docs/02_ac_exact_search.md) and H ([speed](docs/06_screening_speed.md), [accuracy and speed](docs/07_accuracy_and_speed.md)), the [statement index](docs/04_statement_index.md) and [how to rerun](docs/05_reproducing.md) |
| [`notes/`](notes/) | Research logs with the findings, including what did not work, and a [literature survey](notes/literature_nonlinearity_index.md) |
| [`notebooks/`](notebooks/) | Walkthroughs 14-17 of the screening tests and the rounding bounds |
| [`tests/`](tests/) | Tests, including checks of every bound against Newton's method |

## Where the paper's results are

| Result in the paper | Script | Files in `results/` |
|---|---|---|
| Single outages proved by each branch bound | cached values | `figdata.json` |
| Share of pairs bounded on eleven networks, checks against Newton | `g6_soundness.py` | `g6_soundness_*_h17.json` |
| Contraction factor of each outage | `g1_index.py` | `g1_*` |
| Rounding margin | `c12_margin.py` | `margin_*` |
| Search against brute force | `f1_acsearch.py`, `h14_breakers.py` | `f1_*`, `h14_breakers_*` |
| Run time against brute force | `h9_endtoend.py` | `h9_endtoend_*_h19_thermal.json` |
| Chord test | `c3`-`c8`, `c11_systems.py` | `chord_*`, `tiers_*`, `systems_*` |
| AC N-1-1 with redispatch | `d1_ac_adjust.py`, `d2_verify.py`, `d4_secure_witness.py`, `d5_minimax.py` | `d1_*`, `d2_*`, `d4_*`, `d5_*` |
| One screened-out pair | `h18_example_pair.py` | `example_pair_case118.json` |

`results/` also holds the earlier and intermediate runs that the notes discuss.
