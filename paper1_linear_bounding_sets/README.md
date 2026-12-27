# Paper 1: minimum bounding sets in linear network models

*Minimum Bounding Sets for N-1-1 Branch Contingencies Under Thermal and Voltage Limits in Linear Network Models.*
[arXiv:2610.12606](https://arxiv.org/abs/2610.12606)

| Folder | Holds |
|---|---|
| [`guide/`](guide/) | The paper explained section by section. Start at [`00_reading_guide.md`](guide/00_reading_guide.md) |
| [`notebooks/`](notebooks/) | Executed walkthroughs 01-11 (09 measures the gap to AC) |
| [`study/`](study/) | The study scripts as they produced the numbers; [`CODE_MAP.md`](study/CODE_MAP.md) maps scripts to results. They use flat imports, so run them from inside `study/` |
| [`results/`](results/README.md) | Every result file, with a catalog. Load one with `p6bound.common.data.load("<name>")` |
| [`figures/`](figures/) | Figures made by the study scripts |
| [`notes/`](notes/) | Findings: the [study report](notes/P6_study_report.md), the [voltage-model investigation](notes/voltage_exact_investigation.md), the [comparison with the Kaplunovich-Turitsyn filter](notes/KT_comparison.md) and an [AC study on IEEE 118](notes/revision_history/ac_study_ieee118.md) |
| [`tests/`](tests/) | Tests of the library code this paper rests on |

```python
from p6bound.linear.search import setup, Searcher
d = setup("case118")
best, pair, n_weak, n_strong = Searcher(d, eps=0.02, lam=0.8).search(39, +1)

from p6bound.common.data import table_I
table_I()                    # rebuilds Table I from results/
```

The study scripts are kept unchanged, so a few of them read or write paths from the machine they were written on
(for example `/home/user/study/`). Change those paths before running them.
