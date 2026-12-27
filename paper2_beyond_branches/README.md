# Paper 2: beyond branches in linear network models

*N-1-1 Bounding Sets Beyond Branches in Linear Network Models: Injection Elements, Adjustment, and Corrective
Redispatch.* [arXiv:2612.08531](https://arxiv.org/abs/2612.08531)

The paper has three topics. In file names and notes they are Part A (elements that are not branches), Part B
(adjustment between the two contingencies) and Part E (corrective redispatch, here in the DC model).

| Folder | Holds |
|---|---|
| [`scripts/`](scripts/) | One script per study: `a*` Part A, `b*` Part B, `e1_scopf.py` Part E |
| [`results/`](results/) | What the scripts wrote: `mixed_*`, `a5_*`, `adj_*`, `b5_*`, `b6_*`, `e1_*` |
| [`make_figs.py`](make_figs.py), [`figures/`](figures/) | The paper's figures, from the stored results: `uv run python paper2_beyond_branches/make_figs.py` |
| [`docs/`](docs/) | Guides to [Parts A and B](docs/01_parts_A_B.md) and [Part E](docs/02_corrective_redispatch_dc.md), the [statement index](docs/03_statement_index.md) (theorem to code to test) and [how to rerun](docs/04_reproducing.md) |
| [`notes/`](notes/) | Research logs with the findings, including what did not work |
| [`notebooks/`](notebooks/) | Walkthroughs 12 (elements) and 13 (adjustment witnesses) |
| [`tests/`](tests/) | Tests of `p6bound.linear.elements`, `adjust` and `scopf` |
