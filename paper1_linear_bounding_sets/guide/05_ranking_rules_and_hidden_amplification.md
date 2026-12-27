# 5. Why ranking rules cannot bound (Sec. III-E, Fig. 1)

## 5.1 The claim

A **ranking rule** chooses which pairs to study using only single-outage information: base flows, single-outage changes, and perhaps the top-N single outages per monitored branch. The claim is that no such rule can guarantee it keeps the worst pair, because two outages can amplify, cancel or reverse each other far beyond what their single effects show. Kaiser, Strake and Witthaut (2020) established this collective behaviour for linear flow networks, and the paper cites them rather than re-proving it. Fig. 1 is the extreme case, built to make the mechanism visible.

## 5.2 The four-bus example (Fig. 1)

**Buses.** $s$, $a$, $b$, $t$.

**Branches** (susceptances in p.u. on a 100 MVA base):

| Branch | Ends | $b$ |
|---|---|---|
| $k$ | s–t | 4 |
| — | s–a | 2 |
| — | s–b | 1 |
| $j$ | a–t | 8 |
| — | b–t | 4 |
| $m$ (monitored) | a–b | 2 |

**Injections.** $s$: +100 MW, $a$: −26.7 MW ($=-80/3$), $b$: −20 MW, $t$: −53.3 MW ($=-160/3$).

| State | Base | $-k$ | $-j$ | $-k$, then $-j$ |
|---|---|---|---|---|
| Flow on $j$ (MW) | 0.0 | 37.8 | — | — |
| Flow on $m$ (MW) | 1.7 | 1.7 | 1.7 | **30.0** |

What happens:

1. **$j$ carries no base flow**, so $S_j=0$. Losing $j$ alone changes nothing anywhere: $\Delta^j_m=0$.
2. **$m$ is balanced with respect to $k$**: $c_{mk}=0$ (notebook 04 shows this is exact). Losing $k$ alone does not change $m$, $\Delta^k_m=0$, even though $k$ carries 56.7 MW.
3. **After $k$ is lost, $j$ picks up 37.8 MW** of the redistributed flow.
4. **Losing $j$ then forces that flow through $m$**, which jumps from 1.7 to 30.0 MW.

From eq. (4), with $c_{mk}=0$ and $S_j=0$,
$$\Delta^{kj}_m = \xi_m\,\frac{c\;c_{mj}\;S_k}{1-c^2},\qquad c=c_{kj}.$$
Both single changes are zero, so the whole pair change is interaction. It grows without bound as $|c|\to1$, that is, as $k$ and $j$ approach a cut set. Notebook 04 sweeps the susceptance of $j$ to show this blow-up.

## 5.3 The two failure modes

1. **A rule that sees only $f_m, f_k, f_j, \Delta^k_m, \Delta^j_m$ is blind.** For the triple of Fig. 1 those five numbers are identical to those of a branch on a separate loop that the pair leaves unchanged: the same base flow, zero single changes, and $f_j=0$. Any rule that is a function of these five numbers gives both triples the same verdict, but one has a 28 MW jump and the other none. So either the rule studies every pair (no reduction), or it can miss this one.
2. **A rule that pairs the outages with the largest single impacts on $m$ ranks $k$ and $j$ last.** Their single impacts on $m$ are exactly zero.

**What a correct rule needs.** It needs the mutual coupling $c_{kj}$. This is still an N-1 quantity, because $\kappa_{kj}=c_{kj}^2=d_{kj}d_{jk}$ comes from the LODF matrix. Algorithm 1 is a correct rule in exactly this sense. Its weak scores use per-element quantities, and only pairs with large $|c_{kj}|$ get individual attention.

## 5.4 It happens in real systems (Sec. VIII-E)

Fig. 1 is constructed, but the effect is common. At $\lambda=0.8$, a rule that pairs the ten most severe single outages of each branch does **not** contain the worst sequence for:

| System | Criteria missed by the top-10 rule |
|---|---|
| IEEE 118 | 6 of 78 violated criteria |
| ACTIVSg200 | 40 of 120 |
| PEGASE 1354 | 51 of 657 |

On PEGASE 1354 one worst pair contains an element that ranks **1,428th of 1,429** by its single impact on that branch. The script is `paper1_linear_bounding_sets/study/ranks.py`.

## 5.5 Relation to NERC TPL-001 R3.4

The standard asks for the events "expected to produce more severe System impacts," with a documented rationale. A ranking rule documents how pairs were chosen, but not that the skipped pairs are less severe. A bound-based search documents the latter: every skipped pair is skipped because a proven upper bound on its value is below the rating or below a value already found. That is the rationale the Discussion refers to when it argues against fitting a ranking to AC brute-force results.
