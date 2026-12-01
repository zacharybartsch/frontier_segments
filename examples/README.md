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
| Secondary | 11 states | 2010–2013, 2010–2014, 2014–2017 | Observed allocation only — `reference=False`, one summary row per state |

Each state's window is its longest stable-tax-policy overlap, so measured volatility reflects revenue behavior rather than statutory changes.

---

## Data

`data/state_tax_data.csv` — 8,497 rows, 11 states, 2010–2017, 568 KB.

Source: U.S. Census Bureau, **Quarterly Summary of State and Local Government Tax Revenue (QTAX)**. `cat_tax` holds Census government-finance classification codes (`T01` property, `T09` general sales, `T40` individual income, `T41` corporation net income, `T53` severance, and so on), with `TOTAL` the state's all-category total. Revenue is in thousands of dollars.

This is a trimmed extract covering exactly the state-windows the examples use. It is not a separate dataset: the scripts read any file with these eight columns, so pointing `DATA_PATH` at a full QTAX extract works unchanged.

```
date, state, state_abb, cat_tax, cat_str, rev, year, quarter
```

Verified against the full 170,797-row panel: every one of the 1,014 numeric cells in the exported μ/Σ/w arrays matches to 0.0.

---

## Two rules worth knowing before reading the output

**Category selection is derived from the data, not transcribed.** `select_cats()` in `tax_portfolio.py` resolves each state's held categories in three steps, once, from the state's full window — the list is then fixed for every period, so nothing migrates into or out of `Other` partway through.

1. **Eligibility.** A category whose annual or quarterly series has a non-positive or missing *first or last* value is folded into `Other`. Growth is anchored at the endpoints, so that is where a non-positive value makes the percent change undefined. Interior dips are left in place as data.
2. **Size.** Of the eligible categories ranked by start-year revenue share, hold the prefix leaving `Other` nearest 10% of start-year revenue (`TARGET_OTHER`). Revenue folded in at step 1 counts toward that 10%, so a state whose step-1 fold already exceeds the target holds every remaining eligible category separately — nothing is consolidated merely to reduce the asset count.
3. **Repair.** If `Other`'s own first or last value is non-positive, its growth is undefined for the same reason, so the smallest held category is moved across until both endpoints are positive. This is the only reason a category is folded in beyond steps 1 and 2.

For ten of the eleven state-windows this reproduces the lists the paper reports: IL 7 held (`Other` 10.16%), LA 6 (7.85), AL 8 (11.14), KY 7 (11.09), MS 8 (9.35), GA 4 (9.31), MO 6 (9.00), NJ 8 (9.19), OK 6 (10.64), AR 7 (9.21).

**Texas is the exception, and it is worth reading before trusting its row.** Texas holds 14 categories with `Other` at 10.04% of 2010 revenue, which looks ideal and is not. The categories folded at step 1 — `T22` Corporations In General License, plus `T40`, `T41`, `T50`, `T51`, `T01`, `T99` — are collected in annual bursts rather than evenly, so while `Other` is 10.04% of *annual* revenue its *quarterly* level ranges over a factor of 200:

```
21  3688  216  162  256  3829  277  303  162  4249  258  -72  175  31  55  40  64  41  61  39
```

Both endpoints are positive, so step 3 does not fire, but the first quarter's 21 against the fifth's 256 is a +1119% year-over-year change and the twelfth quarter is negative. `Other` ends up with an annualized σ of **2.932**, the largest of any asset in the sample, against 0.206 for Texas's next-most-volatile holding. `T12` is likewise held with an interior −52 and σ = 0.772.

Stricter eligibility trades this against dimension and `Other`'s size. Folding any category with a non-positive value anywhere in the window gives Texas 11 held, `Other` 13.59% and σ 1.776; folding before selection rather than after — the rule under which the paper's Texas row was produced — gives 6 held, `Other` 19.28% and σ 0.266. Texas is the only state any of these choices affects.

## Methodological notes

Two findings from validating this replication changed the package itself, and any earlier output differs accordingly.

**The frontier is anchored at the long-only global minimum variance portfolio**, the minimum of the constrained curve φ²ₛ(r), not at the unconstrained B/C. The two coincide only when the unconstrained solution happens to be non-negative, which fails for most of these state-windows. Using the wrong anchor mislabeled part of the genuine efficient frontier as SW, inflated `gamma_sigma`, and in two states produced a starting active set with no feasible return interval at all.

**`A_i`, `F_i`, `Q_A` and `Q_F` are computed on a Sobol point set**, not by quadrature and not on a uniform lattice. Both earlier approaches failed at these dimensions: the quadrature spread its node budget across N−2 dimensions and left 3 nodes per dimension at N ≥ 7, and the lattice put 99.1% of its points on the simplex boundary at N=9, biasing every region defined by σ > σ_o. New Jersey's `F_i` read 0.3711 on the lattice against 0.2282 on Sobol. Each state's workbook row carries `M` and the convergence error for every statistic. See the main [README](../README.md#relative_performance).

---

## Output

In `examples/output/`:

| File | Contents |
|---|---|
| `tax_portfolio_arrays_primary.xlsx` | `Table I` and `Table II` in the published layouts, then a sheet per primary state: growth, standard deviation, Sharpe ratio and weight in columns, with Σ below |
| `tax_portfolio_arrays_secondary.xlsx` | Same, for the eleven secondary states. `Table I` carries one block per distinct start year, since selection is fixed at each state's own start year |
| `applied_methods_primary.xlsx` | Absolute, quasi-relative and relative tables for IL and LA |
| `applied_methods_secondary.xlsx` | One summary row per secondary state |
| `annual_weights_IL.png`, `annual_weights_LA.png` | Observed allocation's path through risk-return space, year by year |

---

[← Back to README](../README.md) · Worked single-state walkthroughs: [Georgia](../Example_Georgia.md) · [Florida](../Example_Florida.md)
