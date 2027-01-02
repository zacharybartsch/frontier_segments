# Replication: State Tax Portfolio Performance

End-to-end replication of Bartsch (2026), *Evaluating State Tax Portfolio Performance*, using `frontier_segments`. Two scripts take raw quarterly tax revenue and produce every frontier, reference allocation, and performance measure the paper reports.

Everything resolves relative to this directory, so the scripts run from anywhere with no path editing.

```bash
pip install -e ..          # or: pip install frontier_segments
python applied_methods.py  # runs tax_portfolio.py first, then the analysis
```

Outputs land in `examples/output/` (git-ignored). Budget a few hours: most of it is the 2²² = 4,194,304-point Sobol set behind each state's `A_i`, `F_i`, `Q_A` and `Q_F`. `parallel_runner.py` runs the states concurrently, with its worker count capped by memory rather than cores.

---

## What the two scripts do

**`tax_portfolio.py`** turns the raw revenue panel into portfolio inputs. For each state it consolidates tax categories into assets, computes annual percent changes for expected returns and same-quarter-prior-year changes for the covariance matrix, and takes initial weights from the state's own start-year revenue shares. Import it directly (`STATES_PRIMARY`, `STATES_SECONDARY`, `primary`, `secondary`) if you only want the μ, Σ and w arrays.

**`applied_methods.py`** runs the analysis in two sections:

| Section | States | Window | Treatment |
|---|---|---|---|
| Primary | Illinois, Louisiana | 2010–2015 | Full — `reference=True`, all six reference allocations, frontier and annual-weight figures |
| Secondary | 10 states | 2010–2013, 2010–2014, 2014–2017 | Observed allocation only — `reference=False`, one summary row per state |

Each state's window is its longest stable-tax-policy overlap, so measured volatility reflects revenue behavior rather than statutory changes.

---

## Data

`data/state_tax_data.csv` — 8,497 rows, 11 states, 2010–2017, 568 KB. Ten are analyzed; Texas is retained in the extract so the exclusion below can be reproduced.

Source: U.S. Census Bureau, **Quarterly Summary of State and Local Government Tax Revenue (QTAX)**. `cat_tax` holds Census government-finance classification codes (`T01` property, `T09` general sales, `T40` individual income, `T41` corporation net income, `T53` severance, and so on), with `TOTAL` the state's all-category total. Revenue is in thousands of dollars.

This is a trimmed extract covering exactly the state-windows the examples use. It is not a separate dataset: the scripts read any file with these eight columns, so pointing `DATA_PATH` at a full QTAX extract works unchanged.

```
date, state, state_abb, cat_tax, cat_str, rev, year, quarter
```

Verified against the full 170,797-row panel: every one of the 1,014 numeric cells in the exported μ/Σ/w arrays matches to 0.0.

---

## Two rules worth knowing before reading the output

**Category selection is derived from the data, not transcribed.** `select_cats()` in `tax_portfolio.py` resolves each state's held categories in three steps, once, from the state's full window — the list is then fixed for every period, so nothing migrates into or out of `Other` partway through.

1. **Eligibility.** A category is folded into `Other` unless its endpoints permit a percent change. The test is on the **first and last observation**, and it is asymmetric because the percent change is: the first observation is a *denominator*, so it must be strictly **positive** (`x_t/x_0 − 1` is undefined at zero); the last is only a *numerator*, so zero is allowed — a source falling to zero gives a well-defined −100%, a fact about the revenue rather than a failure of the measure. Negatives are barred at both ends, since a sign flip makes the ratio meaningless rather than large (`200/−17 − 1 = −1276%` says nothing about growth). Interior readings are not examined.

   Blanks are read as zero, because that is what they are in this panel. Census writes an explicit `0` when a tax exists and yields nothing — 34,941 such rows — and stops carrying the line once it is permanently zero. Across 2010–2017, 142 of the 161 state-category pairs that are ever blank have a maximum observed value of exactly zero, and the signed reconciliation gap `sum(categories) − TOTAL` shows no trend in the number of blanks, its median being 0 at every blank count. The exception is a category that reports real revenue and *then* goes blank, where filling zero would fabricate a −100% change and corrupt `Other`. `check_blanks_are_zero()` raises on that case rather than warning, because the right response is to drop the state. No analyzed state triggers it; Texas `T50` does, which is one more reason Texas is excluded.

2. **Size.** Of the eligible categories ranked by start-year revenue share, hold the prefix leaving `Other` nearest 10% of start-year revenue (`TARGET_OTHER`). Revenue folded in at step 1 counts toward that 10%, so a state whose step-1 fold already exceeds the target holds every remaining eligible category separately — nothing is consolidated merely to reduce the asset count.
3. **Repair.** `Other` has to clear the same endpoint test, for the same reason, so the smallest held category is moved across until it does. This is the only reason a category is folded in beyond steps 1 and 2.

This reproduces the category list the paper reports for every state in the sample: IL 7 held (`Other` 10.16%), LA 6 (7.85), AL 8 (11.14), KY 7 (11.09), MS 8 (9.35), GA 4 (9.31), MO 6 (9.00), NJ 8 (9.19), OK 6 (10.64), AR 7 (9.21).

**Full rank with four years of data.** Σ is estimated from quarterly year-over-year percent changes, not annual ones. A window of Y years gives 4Y quarters, 4 of which the lag consumes, so T = 4(Y−1) observations, and a mean-centred sample covariance needs T ≥ N+1 for full rank — that is, **N ≤ 4Y − 5**. The four-year windows (2010–2013, 2014–2017) therefore support N up to 11, the five-year windows up to 15, and the six-year up to 19. The largest N here is 9, so the binding case is New Jersey at N=9 against a cap of 11. All twelve state-windows come out full rank and positive definite with `USE_LW = False`, so none of it depends on shrinkage. On *annual* changes a four-year window would give 3 observations and support N ≤ 2, which no state in the sample would satisfy; the quarterly construction is what makes these windows usable.

**Texas is excluded, and not for a reason its tax statutes would reveal.** Texas passes the statutory-stability screen on 2010–2014, but a Census *reclassification* in 2013 moved its franchise tax out of `T22` (Corporations In General License) into `T09` (General Sales and Gross Receipts). `T22` falls from \$4,522M in 2012 to \$227M in 2013 and stays there; `T09` rises from \$25.0B to \$31.0B, **+24% in a single year**, with its Q2/Q1 ratio shifting permanently from 1.04 to 1.79. That is roughly 9% of Texas's tax revenue crossing categories with no change in tax law.

`TOTAL` barely moves (+4% in 2013, the two shifts offsetting), so the break is invisible at the portfolio level and fatal at the asset level — which is the level these moments are measured at. It lands on Texas's largest source, 49.7% of revenue, so no choice of fold rule avoids it. Both of Texas's policy-stable windows straddle 2013; pre-break leaves 2010–2012, two annual changes; and Texas is absent from the 2014–2017 stability group. No Texas window is both policy-stable and classification-stable.

Ohio shows the same reclassification one year later and Pennsylvania a genuine statutory phase-out, but neither is in this sample. `T22` is flat across 2010–2016 for every state that is. The general lesson is that a stability screen run on statutes does not catch a break in the classification, and the data needs checking separately.

## Methodological notes

Two findings from validating this replication changed the package itself, and any earlier output differs accordingly.

**The frontier is anchored at the long-only global minimum variance portfolio**, the minimum of the constrained curve φ²ₛ(r), not at the unconstrained B/C. The two coincide only when the unconstrained solution happens to be non-negative, which fails for most of these state-windows. Using the wrong anchor mislabeled part of the genuine efficient frontier as SW, inflated `gamma_sigma`, and in two states produced a starting active set with no feasible return interval at all.

**`A_i`, `F_i`, `Q_A` and `Q_F` are computed on a Sobol point set**, not by quadrature and not on a uniform lattice. Both earlier approaches failed at these dimensions: the quadrature spread its node budget across N−2 dimensions and left 3 nodes per dimension at N ≥ 7, and the lattice put 99.1% of its points on the simplex boundary at N=9, biasing every region defined by σ > σ_o. New Jersey's `F_i` read 0.3711 on the lattice against 0.2282 on Sobol. Each state's workbook row carries `M` and the convergence error for every statistic. See the main [README](../README.md#relative_performance).

---

## Output

In `examples/output/`:

| File | Contents |
|---|---|
| `tax_portfolio_arrays_primary.xlsx` | `Table I`–`Table VI` in the published layouts, then a sheet per primary state: growth, standard deviation, Sharpe ratio and weight in columns, with Σ below. `Table III` is the absolute measures, `Table IV` the quasi-relative ones against the frontier, and `Table V` the relative ones against the whole feasible set (`P`, `A`, `F`, `Q_A`, `Q_F`) — each reference allocation shown beside its difference from the observed allocation. `Table VI` is the distribution of `A(w)` over the whole point set, by `Q_A` quantile and by moment |
| `tax_portfolio_arrays_secondary.xlsx` | `Table VII` in place of `Table I` and `Table II`, then a sheet per secondary state. `Table VII` holds each statutory stability overlap at its COMMON window rather than giving every state its longest one: a `2010-2014` panel over five states and a `2010-2013` panel over nine, with the 2010 allocation's growth, standard deviation and Sharpe ratio above its weights. States in both overlaps appear in both panels, categories reselected per window. Rows are the union of held sources across both panels in T-code order, so a source a state folds into its `Other` is left blank. `Table VIII` repeats Table IV's five quasi-relative measures in the same two-panel frame, one column per state rather than one per reference allocation, and `Table IX` does the same for Table V's seven relative measures. Every note carries the observation counts behind its panel; Table IX's also gives the Sobol point count. Table IX runs a 2²²-point Sobol set through all fourteen columns and dominates this workbook's runtime |
| `applied_methods_primary.xlsx` | Absolute, quasi-relative and relative tables for IL and LA |
| `applied_methods_secondary.xlsx` | One summary row per secondary state |
| `annual_weights_IL.png`, `annual_weights_LA.png` | Observed allocation's path through risk-return space, year by year |

---

[← Back to README](../README.md) · Worked single-state walkthroughs: [Georgia](../Example_Georgia.md) · [Florida](../Example_Florida.md)
