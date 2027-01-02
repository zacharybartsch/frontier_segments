"""
Tax portfolio inputs: builds the expected-return vector, covariance matrix and
observed weight vector for each state-window analyzed in Bartsch (2026),
"Evaluating State Tax Portfolio Performance".

Returns are annual percent changes in revenue; the covariance matrix is built
from same-quarter-prior-year changes, which removes seasonality without
differencing away the level. Observed weights are each state's own start-year
revenue shares.

Run directly to export the arrays, or import STATES_PRIMARY, STATES_SECONDARY,
primary and secondary to use them. See examples/README.md.

Author: Zachary Bartsch, 2026
"""
import pandas as pd
import numpy as np

# ── Config ───────────────────────────────────────────────────────────────────
from pathlib import Path

HERE      = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "state_tax_data.csv"
OUT_DIR   = HERE / "output"

# DATA_PATH points at the trimmed replication extract shipped with this repo
# (11 states, 2010-2017 -- exactly the windows the examples use). Point it at
# a full Census QTAX extract with the same columns and everything below runs
# unchanged; see examples/README.md for the column contract.

USE_LW    = False   # ← toggle Ledoit-Wolf shrinkage on/off
EXPORT_NP = True    # ← write mu/sigma/w arrays to Excel when True

# ── State groups ─────────────────────────────────────────────────────────────
# Each state's window is its longest interval free of substantial statutory
# tax changes, so measured volatility reflects revenue behavior rather than
# policy changes. Initial portfolio weights come from each state's own
# start_year revenue shares.
#
# 'cats' -- the categories held as separate assets -- is NOT listed here. It is
# derived from the data by select_cats() below, in two steps:
#
#   1. Eligibility. A category reporting a non-positive annual or quarterly
#      value anywhere in the state's window is folded into 'Other' regardless
#      of its size, because percent changes off a zero or negative base are
#      undefined rather than volatile.
#   2. Size. Of the eligible categories ranked by start-year share, hold the
#      prefix that leaves 'Other' nearest TARGET_OTHER percent of start-year
#      revenue. The revenue folded in at step 1 counts toward 'Other', so a
#      state whose step-1 fold already exceeds the target holds every
#      remaining eligible category separately.
#
# Nothing else is folded in. The one further trigger is 'Other' itself turning
# non-positive, which would make its own returns undefined; select_cats()
# repairs that by moving the smallest held category across until 'Other' is
# positive throughout the window.
#
# Primary section: the one state pair with a full 6-year overlap (2010-2015)
# — directly replaces the old FL/GA example.
STATES_PRIMARY = {
    'IL': {'name': 'Illinois',  'start_year': 2010, 'end_year': 2015},
    'LA': {'name': 'Louisiana', 'start_year': 2010, 'end_year': 2015},
}

# Secondary section: states with 4-5 years of stable-policy overlap (rather
# than the primary pair's 6), each given its LONGEST available window from
# the same overlaps file. Illinois and Louisiana reappear here too, one year
# shorter (2010-2014) than in the primary section — same start year, so same
# category list — alongside states that only have a 4-5-year overlap at all.
STATES_SECONDARY = {
    # 2010-2014 (5-year overlap)
    'AL': {'name': 'Alabama',     'start_year': 2010, 'end_year': 2014},
    'IL': {'name': 'Illinois',    'start_year': 2010, 'end_year': 2014},
    'KY': {'name': 'Kentucky',    'start_year': 2010, 'end_year': 2014},
    'LA': {'name': 'Louisiana',   'start_year': 2010, 'end_year': 2014},
    'MS': {'name': 'Mississippi', 'start_year': 2010, 'end_year': 2014},
    # Texas is EXCLUDED, though its 2010-2014 window passes the statutory
    # stability screen. A Census reclassification in 2013 moved the franchise
    # tax out of T22 (Corporations In General License) and into T09 (General
    # Sales and Gross Receipts): T22 falls from $4,522M in 2012 to $227M in
    # 2013 and stays there, while T09 jumps from $25.0B to $31.0B, +24% in one
    # year, with its Q2/Q1 ratio shifting permanently from 1.04 to 1.79. That
    # is about 9% of Texas's tax revenue moving between categories with no
    # change in tax law. TOTAL is unaffected (+4% in 2013, the two moves
    # offsetting), so the break is invisible at the portfolio level and fatal
    # at the asset level, which is the level these moments are measured at --
    # and it lands on Texas's largest source, 49.7% of revenue.
    #
    # Both of Texas's policy-stable windows (2010-2013, 2010-2014) straddle
    # the break. Pre-break leaves 2010-2012: two annual changes, too few.
    # Post-break, Texas is absent from the 2014-2017 stability group. So no
    # Texas window is both policy-stable and classification-stable. Ohio shows
    # the same reclassification in 2014; no other state in this sample is
    # affected, and T22 is flat for all of them.
    # 2010-2013 (4-year overlap; states not already covered by the 5yr group)
    'GA': {'name': 'Georgia',     'start_year': 2010, 'end_year': 2013},
    'MO': {'name': 'Missouri',    'start_year': 2010, 'end_year': 2013},
    'NJ': {'name': 'New Jersey',  'start_year': 2010, 'end_year': 2013},
    'OK': {'name': 'Oklahoma',    'start_year': 2010, 'end_year': 2013},
    # 2014-2017 (4-year overlap; disjoint window)
    'AR': {'name': 'Arkansas',    'start_year': 2014, 'end_year': 2017},
}


# ── 1. Load raw data (once; filtered per-state/window inside process_states) ─
raw_full = pd.read_csv(DATA_PATH)
raw_full.columns = raw_full.columns.str.lower().str.strip()
raw_full = raw_full[raw_full['state'].notna() & (raw_full['state'] != '')]


# ── 1b. Derive each state's held categories ─────────────────────────────────
TARGET_OTHER = 10.0      # 'Other' aims for this percent of start-year revenue
R_F = 0.0                # risk-free rate for the Sharpe measures


def _window_frames(name, y0, y1):
    """
    Quarterly and annual revenue by category over one state's window.

    NaN is preserved rather than filled: a category with no row in a period is
    missing data, which the endpoint test below has to be able to see.
    """
    sr = raw_full[(raw_full['state'] == name)
                  & (raw_full['year'].between(y0, y1))].copy()
    sr['period'] = sr['year'] * 4 + sr['quarter']
    qtr = sr.pivot_table(index='period', columns='cat_tax',
                         values='rev', aggfunc='sum')
    ann = sr.pivot_table(index='year', columns='cat_tax',
                         values='rev', aggfunc='sum')
    return qtr.sort_index(), ann.sort_index()


def _endpoints_usable(qtr_series, ann_series):
    """
    True when a source's window endpoints permit a percent change.

    The test is on the FIRST and LAST observation, and it is asymmetric
    because the percent change is:

      * The first observation is a denominator. r = x_t / x_0 - 1 is undefined
        at x_0 = 0, so it must be strictly positive.
      * The last observation is only a numerator. A source that falls to zero
        gives a well-defined -100%, which is a fact about the revenue rather
        than a failure of the measure, so zero is permitted there.

    Negatives are barred at both ends. A sign flip does not make the ratio
    large, it makes it meaningless -- 200/-17 - 1 = -1276% says nothing about
    growth. Interior readings are not examined.

    Blanks are read as zero, which is what they are in this panel; see
    check_blanks_are_zero, which refuses any state where they are not.
    """
    q, a = qtr_series.fillna(0.0), ann_series.fillna(0.0)
    if len(q) < 8 or len(a) < 2:
        return False                      # too short to form a change at all
    return bool(q.iloc[0] > 0 and a.iloc[0] > 0
                and q.iloc[-1] >= 0 and a.iloc[-1] >= 0)


def check_blanks_are_zero(states, label):
    """
    Refuse any state whose window contains a blank that cannot be read as zero.

    A blank in this panel normally means the category is zero: Census writes an
    explicit 0 when a tax exists and yields nothing (34,941 such rows), and
    stops carrying the line once it is permanently zero. Across 2010-2017, 142
    of the 161 state-category pairs that are ever blank have a maximum observed
    value of exactly zero, and the signed reconciliation gap
    sum(categories) - TOTAL shows no trend in the number of blanks -- its
    median is 0 at every blank count -- so blanks are not concealing revenue.

    The exception is a category that reports real revenue and then goes blank,
    where the blank is a genuine gap rather than a zero. Filling it with zero
    would fabricate a -100% change and corrupt 'Other'. None of the states
    analyzed here has one; Texas T50 does, which is one more reason Texas is
    excluded. This raises rather than warns, because the right response is to
    drop the state, and that is a decision to make deliberately.
    """
    for abb, cfg in states.items():
        qtr, ann = _window_frames(cfg['name'], cfg['start_year'], cfg['end_year'])
        for c in [c for c in ann.columns if c != 'TOTAL']:
            blanks = int(qtr[c].isna().sum()) + int(ann[c].isna().sum())
            if blanks and float(qtr[c].max(skipna=True) or 0.0) > 0:
                raise ValueError(
                    f"[{label}:{abb}] {cfg['name']} {c} reports revenue up to "
                    f"{qtr[c].max():,.0f} and is then blank for {blanks} "
                    f"period(s). That blank is missing data, not a zero, so "
                    f"this state cannot be used -- drop it from the group.")


def select_cats(states, label, target_other=TARGET_OTHER):
    """
    Fill each state's 'cats' -- the categories held as separate assets.

    Step 1, eligibility: fold a category into 'Other' unless its endpoints
    permit a percent change -- first observation strictly positive, because it
    is a denominator, and last observation merely non-negative, because it is
    only a numerator. See _endpoints_usable. Interior readings are not tested.

    Step 2, size: rank the eligible categories by start-year share and hold
    the prefix leaving 'Other' nearest `target_other`. The step-1 revenue is
    already inside 'Other', so it counts toward the target. Where that fold
    alone overshoots the target, no further category can bring 'Other' closer,
    so every remaining eligible category is held separately -- nothing is
    consolidated merely to reduce the asset count.

    Step 3, repair: 'Other' is a sum over the unheld categories, and it has to
    clear the same endpoint test for the same reason. The smallest held
    category is moved across until it does. This is the only reason a category
    is folded in beyond steps 1 and 2.

    Category membership is not time-varying. The list is resolved once, here,
    from the state's full window, then held fixed for every period of that
    window -- nothing enters or leaves 'Other' partway through.

    Interior non-positive or missing readings are reported, not acted on: they
    do not change the selection but they do drive a category's measured
    volatility, so they are worth seeing.
    """
    for abb, cfg in states.items():
        qtr, ann = _window_frames(cfg['name'], cfg['start_year'], cfg['end_year'])
        cats = [c for c in ann.columns if c != 'TOTAL']

        folded = sorted(c for c in cats
                        if not _endpoints_usable(qtr[c], ann[c]))

        total = float(ann.loc[cfg['start_year'], 'TOTAL'])
        share = (ann.loc[cfg['start_year'], cats].fillna(0.0) / total * 100.0)
        elig = share.drop(index=folded).sort_values(ascending=False)

        cum = [0.0] + list(elig.cumsum())
        k = min(range(len(cum)), key=lambda j: abs((100.0 - cum[j]) - target_other))
        keep = list(elig.index[:k])

        q0, a0 = qtr.fillna(0.0), ann.fillna(0.0)
        moved = []
        while keep:
            held = [c for c in keep if c in q0.columns]
            if _endpoints_usable(q0['TOTAL'] - q0[held].sum(axis=1),
                                 a0['TOTAL'] - a0[held].sum(axis=1)):
                break
            moved.append(keep.pop())

        cfg['cats'] = keep
        interior = sorted(c for c in keep
                          if (q0[c] <= 0).any() or qtr[c].isna().any())
        other_share = 100.0 - float(share[keep].sum()) if keep else 100.0
        print(f"[{label}:{abb}] {len(keep)} held, 'Other' "
              f"{other_share:.2f}% of {cfg['start_year']} revenue"
              + (f"; folded (unusable endpoints): {folded}" if folded else "")
              + (f"; moved to make 'Other' endpoints usable: {moved}" if moved else "")
              + (f"; HELD WITH INTERIOR ZERO/NEGATIVE/MISSING: {interior}" if interior else ""))
    return states


check_blanks_are_zero(STATES_PRIMARY,   'Primary')
check_blanks_are_zero(STATES_SECONDARY, 'Secondary')

select_cats(STATES_PRIMARY,   'Primary')
select_cats(STATES_SECONDARY, 'Secondary')


# ── 2. Wide format helpers ────────────────────────────────────────────────────
def make_wide_annual(df_ann, sub_cats, years):
    keep = sub_cats + ['TOTAL']
    wide = (
        df_ann[df_ann['cat_tax'].isin(keep)]
        .pivot_table(index='cat_tax', columns='year', values='rev', aggfunc='sum')
    )[years]
    wide.loc['Other'] = wide.loc['TOTAL'] - wide.loc[sub_cats].sum()
    return wide

def make_wide_quarterly(df_qtr, sub_cats, periods):
    keep = sub_cats + ['TOTAL']
    wide = (
        df_qtr[df_qtr['cat_tax'].isin(keep)]
        .pivot_table(index='cat_tax', columns='period', values='rev', aggfunc='sum')
    )[periods]
    wide.loc['Other'] = wide.loc['TOTAL'] - wide.loc[sub_cats].sum()
    return wide.drop(index='TOTAL')


# ── 3. Annual pct changes & summary stats (Table II) ─────────────────────────
def add_stats(wide, chg_years):
    pch = pd.DataFrame(index=wide.index)
    for y in chg_years:
        pch[y] = wide[y] / wide[y - 1] - 1
    pch['ret_a'] = pch[chg_years].mean(axis=1)
    pch['sd_a']  = pch[chg_years].std(axis=1, ddof=1)
    return pch


# ── 4. Quarterly pct changes for sigma ────────────────────────────────────────
def quarterly_pch(wide, periods):
    pch = pd.DataFrame(index=wide.index)
    for i in range(4, len(periods)):          # same quarter, prior year — removes seasonality
        pch[periods[i]] = wide[periods[i]] / wide[periods[i - 4]] - 1
    return pch


# ── 5. Return vectors & covariance matrices ───────────────────────────────────
def mu_sigma(ann_pch, qtr_pch, order, chg_years, state_name='', lw=False):
    mu       = ann_pch.loc[order, chg_years].mean(axis=1).values
    qtr_data = qtr_pch.loc[order].values

    if lw:
        from sklearn.covariance import LedoitWolf as _LW
        _lw   = _LW().fit(qtr_data.T)
        sigma = _lw.covariance_ * 4
        cond  = float(np.linalg.cond(np.cov(qtr_data)))
        print(f"[{state_name}] Sample cov condition number: {cond:.2e}")
        print(f"[{state_name}] Ledoit-Wolf applied: α = {_lw.shrinkage_:.4f}\n")
    else:
        sigma = np.cov(qtr_data)              # YoY returns are already annual-scale; no ×4

    return mu, sigma

def weights_initial(wide, order, weight_year):
    """
    The observed allocation: each held category's share of the start year's
    revenue, with 'Other' taking the remainder.

    `wide` is the ANNUAL frame, so every weight is the start year's four
    quarters summed over that year's TOTAL. This is deliberate, because state
    tax revenue is structurally seasonal and reading the allocation off any
    single quarter would misstate it badly. In 2010, Illinois T19 (Other
    Selective Sales) is 3.9% of revenue in Q2 and 10.2% in Q3 against an
    annual 5.8%, and Louisiana T40 (Individual Income) runs 19.6% in Q1
    against an annual 27.1% -- swings of 4.5 and 7.4 percentage points. The
    annual sum removes the within-year collection calendar and leaves the
    composition, which is what the portfolio weight is meant to be.

    The same annual shares drive Table I Panel B, so the table and the
    weights are the same numbers. _write_table_i asserts it on every export.
    """
    total = wide.loc['TOTAL', weight_year]
    return wide.loc[order, weight_year].values / total

def unconstrained_mvp(sigma, names):
    inv  = np.linalg.inv(sigma)
    ones = np.ones(len(names))
    w    = inv @ ones / (ones @ inv @ ones)
    return dict(zip(names, w))

def print_np(name, arr):
    if arr.ndim == 1:
        vals = ', '.join(f'{x:.8f}' for x in arr)
        print(f'{name} = np.array([{vals}])')
    else:
        rows = ',\n '.join(
            '[' + ', '.join(f'{x:.8f}' for x in row) + ']'
            for row in arr
        )
        print(f'{name} = np.array([\n {rows}])')
    print()


# ── 6. Per-group pipeline: each state uses its own start_year/end_year ───────
def process_states(states, label):
    """
    Run the full annual/quarterly/mu-sigma pipeline for one state group,
    each state using its own window (cfg['start_year']..cfg['end_year']).
    Returns a dict of {field: {abb: value}} for: wide_ann, wide_qtr, ann_pch,
    qtr_pch, mu, sigma, w, order, years, chg_years.
    """
    result = {k: {} for k in
               ('wide_ann', 'wide_qtr', 'ann_pch', 'qtr_pch',
                'mu', 'sigma', 'w', 'order', 'years', 'chg_years')}

    for abb, cfg in states.items():
        years     = list(range(cfg['start_year'], cfg['end_year'] + 1))
        chg_years = years[1:]
        order     = cfg['cats'] + ['Other']

        state_raw = raw_full[(raw_full['state'] == cfg['name'])
                              & (raw_full['year'].between(years[0], years[-1]))].copy()

        df_ann = state_raw.groupby(['year', 'cat_tax'], as_index=False)['rev'].sum()

        state_raw['period'] = state_raw['year'] * 4 + state_raw['quarter']
        df_qtr  = state_raw.groupby(['period', 'cat_tax'], as_index=False)['rev'].sum()
        periods = sorted(df_qtr['period'].unique())

        wide_ann = make_wide_annual(df_ann, cfg['cats'], years)
        wide_qtr = make_wide_quarterly(df_qtr, cfg['cats'], periods)
        pch      = add_stats(wide_ann, chg_years)
        qpch     = quarterly_pch(wide_qtr, periods)

        if (wide_qtr <= 0).any().any():
            bad = list(wide_qtr.index[(wide_qtr <= 0).any(axis=1)])
            print(f"[{label}:{abb}] WARNING — zero/negative quarterly revenue in: {bad}")
        if ~np.isfinite(qpch.values).all():
            bad = list(qpch.index[(~np.isfinite(qpch.values)).any(axis=1)])
            print(f"[{label}:{abb}] WARNING — NaN/inf in quarterly pct changes for: {bad}")

        mu, sigma = mu_sigma(pch, qpch, order, chg_years, f'{label}:{abb}', lw=USE_LW)
        w = weights_initial(wide_ann, order, cfg['start_year'])

        result['wide_ann'][abb] = wide_ann
        result['wide_qtr'][abb] = wide_qtr
        result['ann_pch'][abb]  = pch
        result['qtr_pch'][abb]  = qpch
        result['mu'][abb]       = mu
        result['sigma'][abb]    = sigma
        result['w'][abb]        = w
        result['order'][abb]    = order
        result['years'][abb]    = years
        result['chg_years'][abb] = chg_years

    return result


primary   = process_states(STATES_PRIMARY,   'Primary')
secondary = process_states(STATES_SECONDARY, 'Secondary')


# ── 6b. Table VII groups: each overlap held at its COMMON window ────────────
# STATES_SECONDARY gives every state its LONGEST window, so its states sit on
# three different windows and their columns are not strictly comparable.
# Table VII does the opposite: it fixes the window and shows the whole
# stability-overlap group on it. The five-year group therefore reappears
# inside the four-year one, one year shorter, with its categories reselected
# for that window rather than carried over.
#
# Texas belongs to both overlaps on the statutory screen and is excluded from
# both here: the 2013 Census move of the franchise tax from T22 (Corporations
# In General License) to T09 (General Sales and Gross Receipts) breaks its
# largest source mid-sample. See the note on STATES_SECONDARY.
_VII_ABB = {'Alabama': 'AL', 'Georgia': 'GA', 'Illinois': 'IL',
            'Kentucky': 'KY', 'Louisiana': 'LA', 'Mississippi': 'MS',
            'Missouri': 'MO', 'New Jersey': 'NJ', 'Oklahoma': 'OK'}


def _vii_group(names, y0, y1):
    return {_VII_ABB[n]: {'name': n, 'start_year': y0, 'end_year': y1}
            for n in names}


STATES_VII = {
    '2010-2014': _vii_group(['Alabama', 'Illinois', 'Kentucky', 'Louisiana',
                             'Mississippi'], 2010, 2014),
    '2010-2013': _vii_group(['Alabama', 'Georgia', 'Illinois', 'Kentucky',
                             'Louisiana', 'Mississippi', 'Missouri',
                             'New Jersey', 'Oklahoma'], 2010, 2013),
}

vii = {}
for _lbl, _grp in STATES_VII.items():
    check_blanks_are_zero(_grp, f'VII {_lbl}')
    select_cats(_grp, f'VII {_lbl}')
    vii[_lbl] = process_states(_grp, f'VII {_lbl}')
del _lbl, _grp


# ── 7. Reporting ──────────────────────────────────────────────────────────────
def report_group(states, res, label):
    for abb, cfg in states.items():
        order = cfg['cats'] + ['Other', 'TOTAL']
        print("=" * 60)
        print(f"TABLE II — {label}: {cfg['name']} ({abb}, {cfg['start_year']}-{cfg['end_year']})"
              f"  (cat_tax | ret_a | sd_a)")
        print("=" * 60)
        print(res['ann_pch'][abb][['ret_a', 'sd_a']].reindex(order).to_string(float_format="{:.6f}".format))
        print()

    print(f"Unconstrained MVP weights — {label}:")
    for abb, cfg in states.items():
        mvp = unconstrained_mvp(res['sigma'][abb], res['order'][abb])
        print(f"  {cfg['name']}: { {k: f'{v:.4f}' for k, v in mvp.items()} }")
    print()

    for abb, cfg in states.items():
        print("=" * 60)
        print(f"{label}: {cfg['name']} ({abb}, {cfg['start_year']}-{cfg['end_year']})"
              f" — categories: {res['order'][abb]}")
        print("=" * 60)
        print_np(f'mu_{abb}',    res['mu'][abb])
        print_np(f'sigma_{abb}', res['sigma'][abb])
        print_np(f'w_{abb}',     res['w'][abb])

report_group(STATES_PRIMARY,   primary,   'Primary')
report_group(STATES_SECONDARY, secondary, 'Secondary')


# ── 8. Excel export of mu/sigma/w arrays ──────────────────────────────────────
# Category code -> display name, taken from the data's own cat_str so exported
# tables carry the published row labels rather than bare T-codes.
_CAT_NAME = (raw_full.drop_duplicates('cat_tax')
                     .set_index('cat_tax')['cat_str'].to_dict())


def cat_label(code):
    """'T09 General Sales and Gross Receipts Taxes' -> 'General Sales ...'."""
    if code == 'TOTAL':
        return 'Total'
    if code == 'Other':
        return 'Other'
    return str(_CAT_NAME.get(code, code)).split(maxsplit=1)[-1]


def state_table(res, abb):
    """
    One state's portfolio inputs, column-oriented -- the orientation the
    published Table II uses. A row per tax source; Growth, Standard Deviation,
    Sharpe Ratio and Weight down columns.

    Growth is the arithmetic mean annual percent change. Standard Deviation is
    the *quarterly* year-over-year standard deviation, sqrt of the covariance
    diagonal, not the annual sd -- six annual changes cannot give a full-rank
    Sigma, so the quarterly series carries the second moment. Sharpe Ratio is
    Growth / Standard Deviation and is therefore invariant to percent scaling.
    Values are decimals here; table_ii() scales to percent.

    The last row is TOTAL, the state's whole tax portfolio: it has moments but
    no weight, so Weight is NaN there. Returns (inputs, sigma), both frames
    indexed by category code with TOTAL last.
    """
    order     = res['order'][abb]
    order_t   = order + ['TOTAL']
    mu, w     = res['mu'][abb], res['w'][abb]
    chg_years = res['chg_years'][abb]

    # TOTAL mu: mean of its annual pct changes (already in ann_pch)
    mu_total = float(res['ann_pch'][abb].loc['TOTAL', chg_years].mean())
    # TOTAL YoY quarterly pct changes (consistent with quarterly_pch)
    _total_qtr = res['wide_qtr'][abb].sum(axis=0)
    _total_pch = np.array([_total_qtr.iloc[i] / _total_qtr.iloc[i - 4] - 1
                           for i in range(4, len(_total_qtr))])
    # Augmented sigma: append TOTAL as last row/col
    _aug_data = np.vstack([res['qtr_pch'][abb].loc[order].values, _total_pch])
    sigma_t   = np.cov(_aug_data)

    growth = np.append(np.asarray(mu, dtype=float), mu_total)
    sd     = np.sqrt(np.diag(sigma_t))
    weight = np.append(np.asarray(w, dtype=float), np.nan)

    inputs = pd.DataFrame({'Growth': growth,
                           'Standard Deviation': sd,
                           'Sharpe Ratio': growth / sd,
                           'Weight': weight},
                          index=order_t)
    sigma = pd.DataFrame(sigma_t, index=order_t, columns=order_t)
    return inputs, sigma


def _union_order(selected_lists):
    """
    The row order shared by Table I Panel B and Table II: the union of the
    states' held categories in Census T-code order.

    T-code order is what the published tables use, and it has the property
    that matters here -- it does not depend on any one state's ranking, so
    adding a state reorders nothing. Both tables call this, so their rows
    cannot drift apart. 'Other' is excluded; each caller appends it, and
    Table II appends 'TOTAL' after that.
    """
    return sorted({c for lst in selected_lists for c in lst if c != 'Other'})


def table_ii(states, res, percent=True):
    """
    The published Table II: a row per tax source over the union of the group's
    states, and a Growth / Standard Deviation / Sharpe Ratio column group per
    state.

    A state that does not hold a source separately gets NaN, which exports as
    the published '-'. That differs from Table I Panel B deliberately: there a
    0.0 is a real share of revenue, here there is no moment to report because
    the source sits inside that state's 'Other'.

    Rows are in Census T-code order via _union_order, the same order Table I
    Panel B uses, then 'Other', then 'Total'. The two tables therefore line up
    row for row, and neither depends on any one state's ranking. Growth and
    Standard Deviation are scaled to percent when `percent`; Sharpe Ratio is a
    ratio of the two and is never scaled.
    """
    frames = {abb: state_table(res, abb)[0] for abb in states}

    seq = _union_order(res['order'][abb] for abb in states) + ['Other', 'TOTAL']

    cols, data = [], {}
    for abb in states:
        f = frames[abb].reindex(seq)
        for stat in ('Growth', 'Standard Deviation', 'Sharpe Ratio'):
            v = f[stat].to_numpy(dtype=float)
            if percent and stat != 'Sharpe Ratio':
                v = v * 100.0
            cols.append((abb, stat))
            data[(abb, stat)] = v

    return pd.DataFrame(data,
                        index=[cat_label(c) for c in seq],
                        columns=pd.MultiIndex.from_tuples(cols))


def _write_table_i(_writer, states, res, target=90.0):
    """
    Write a single 'Table I' sheet: Panel A, the base-year totals, Panel B.

    One block, whatever start years the group mixes. Each column is that
    state's own consolidation at its own start year -- the year its category
    list was fixed and its weights were taken from -- so columns stay
    independent and a state's 'Other' does not move when another state is
    added. Where the group spans more than one start year, a 'Base Year' row
    names each column's year rather than implying a single cross-section.

    Rows are in Census T-code order with 'Other' last, matching Table II.

    Frames go in first because to_excel is what creates the sheet; the title
    and note cells are written afterwards from the recorded row positions.
    """
    names = [cfg['name'] for cfg in states.values()]
    years = {cfg['name']: cfg['start_year'] for cfg in states.values()}
    sel = {cfg['name']: [c for c in res['order'][a] if c != 'Other']
           for a, cfg in states.items()}
    t = table_i(names, years, target, selection=sel)
    pa, pb, tot = t['panel_a'], t['panel_b'], t['totals']

    # Panel B IS the initial allocation in percent, so it must equal the w
    # vectors the pipeline built. Assert rather than trust: if the selection
    # rule and the table ever diverge, this fails loudly instead of publishing
    # a Panel B that disagrees with the Sigma on the next sheet.
    for _abb, _cfg in states.items():
        _w = dict(zip(res['order'][_abb], np.asarray(res['w'][_abb], float)))
        _got = pb[_cfg['name']].to_numpy(dtype=float) / 100.0
        _want = np.array([_w.get(c, 0.0) for c in t['union']] + [_w['Other']])
        _gap = float(np.abs(_got - _want).max())
        if _gap > 1e-12:
            raise AssertionError(
                f"Table I Panel B disagrees with the w vector for "
                f"{_cfg['name']} by {_gap:.3e}")

    span = (f"{min(years.values())}" if len(set(years.values())) == 1
            else f"{min(years.values())}-{max(years.values())}")

    r, labels = 0, []
    labels.append((r + 1, 2, f'Table I: State Tax Revenue Sources, {span}'))
    r += 2
    labels.append((r + 1, 2, 'Panel A: Tax Sources by State, Percent'))
    pa.to_excel(_writer, sheet_name='Table I', startrow=r + 1, startcol=1)
    pct = [(r + 3, r + 2 + len(pa))]
    r += 2 + len(pa) + 1

    tot.to_excel(_writer, sheet_name='Table I', startrow=r, startcol=1,
                 header=False)
    tot_rows = (r + 1, r + len(tot))
    r += len(tot) + 1

    labels.append((r + 1, 2,
                   'Panel B: Consolidated Tax Sources by State, Percent '
                   '(= initial weights x 100)'))
    pb.to_excel(_writer, sheet_name='Table I', startrow=r + 1, startcol=1)
    pct.append((r + 3, r + 2 + len(pb)))
    r += 2 + len(pb) + 1

    labels.append((r + 1, 2,
                   'Source: Quarterly Summary of State & Local Tax Revenue '
                   '(US Census Bureau); population from the Census revised '
                   'intercensal estimates.'))
    labels.append((r + 2, 2,
                   "Note: rows are in Census T-code order with 'Other' last. "
                   "Panel B shows the categories each state holds as separate "
                   "assets -- the largest by base-year share leaving 'Other' "
                   f"nearest {100.0 - target:g}%, less any folded in for "
                   "unusable endpoints. A 0.0 means the state did not hold "
                   "that source separately: its revenue sits in that state's "
                   "'Other', so each state's 'Other' is unchanged by which "
                   "other states appear. These are the assets priced in "
                   "Table II."))
    labels.append((r + 3, 2, 'Largest category not held separately: ' + '; '.join(
        f"{n}: {cat_label(c)} at {v:.2f}%"
        for n in names for c, v in [t['omitted'][n]] if c is not None)))

    ws = _writer.sheets['Table I']
    for row, col, text in labels:
        ws.cell(row, col, text)
    for lo, hi in pct:
        for row in ws.iter_rows(min_row=lo, max_row=hi, min_col=3):
            for c in row:
                c.number_format = '0.00'
    for row in ws.iter_rows(min_row=tot_rows[0], max_row=tot_rows[1], min_col=3):
        for c in row:
            c.number_format = '#,##0.0'
    if 'Base Year' in tot.index:
        bry = tot_rows[0] + list(tot.index).index('Base Year')
        for c in ws[bry][2:]:
            c.number_format = '0'
    ws.column_dimensions['B'].width = 58


# Reference allocations, in the order frontier_segments builds them, which is
# also the order the published tables and Figure II number them.
_REF_NUM = ['i)', 'ii)', 'iii)', 'iv)', 'v)', 'vi)']
_REF_WHAT = ['Maximum growth rate conditional on variance',
             'Minimum variance conditional on growth rate',
             'Global minimum variance',
             'Global maximum growth rate',
             'Maximum Sharpe',
             'EF with minimum Dissimilarity Index']


def _pct(v):
    """A measure as a percent, with the degenerate cases reported as 100."""
    if v is None:
        # rho is a percentile within the feasible range at a fixed sigma (or a
        # fixed r). At the global minimum variance that range of returns
        # collapses to a point, and at the global maximum return the range of
        # sigmas does, so the percentile is 0/0. The portfolio does attain the
        # best value available to it, so it is reported as 100 -- which is the
        # convention the published tables use.
        return 100.0
    return float(v) * 100.0


def performance_frames(states, res, rf=R_F):
    """
    Build Table III (absolute) and Table IV (quasi-relative) for a group.

    Returns {abb: {'abs': rows, 'quasi': rows, 'year': int}} where each `rows`
    is a list of (label, allocation_value, [(value, delta), ...]) over the six
    reference allocations, and a weight block keyed by category code.

    Every column is one reference allocation from frontier_segments'
    _reference_portfolios, in its construction order, so the numerals here
    mean what they mean in Figure II and in the published tables.
    """
    import frontier_segments.frontier_segments as fs

    out = {}
    for abb, cfg in states.items():
        mu = np.asarray(res['mu'][abb], dtype=float)
        Sigma = np.asarray(res['sigma'][abb], dtype=float)
        w_o = np.asarray(res['w'][abb], dtype=float)
        order = list(res['order'][abb])
        cloud = fs.compute_cloud(mu, Sigma)
        refs = fs._reference_portfolios(cloud, w_o, rf=rf)

        def moments(w):
            r = float(w @ mu) * 100.0
            sd = float(np.sqrt(max(w @ Sigma @ w, 0.0))) * 100.0
            return r, sd, (r - rf * 100.0) / sd if sd > 0 else float('nan')

        q_o = fs.quasi_relative_performance(cloud, w_o, sd=True, rf=rf,
                                            verbose=False)
        r_o, sd_o, sh_o = moments(w_o)

        cols = []
        for ref in refs:
            if ref['w'] is None:
                cols.append(None)
                continue
            w_k = np.asarray(ref['w'], dtype=float)
            r_k, sd_k, sh_k = moments(w_k)
            q_k = fs.quasi_relative_performance(cloud, w_k, sd=True, rf=rf,
                                                verbose=False)
            cols.append({
                'w': dict(zip(order, w_k * 100.0)),
                'moments': (r_k, sd_k, sh_k),
                'quasi': (_pct(q_k['gamma_r']), _pct(q_k['gamma_sigma']),
                          _pct(q_k['gamma_sharpe']), _pct(q_k['rho_r']),
                          _pct(q_k['rho_sigma'])),
                # Dissimilarity is half the L1 distance between the two
                # allocations, i.e. the total weight that has to move.
                'diss': 0.5 * float(np.abs(w_k - w_o).sum()) * 100.0,
            })

        out[abb] = {
            'year': cfg['start_year'],
            'obs_w': dict(zip(order, w_o * 100.0)),
            'obs_moments': (r_o, sd_o, sh_o),
            'obs_quasi': (_pct(q_o['gamma_r']), _pct(q_o['gamma_sigma']),
                          _pct(q_o['gamma_sharpe']), _pct(q_o['rho_r']),
                          _pct(q_o['rho_sigma'])),
            'cols': cols,
        }
    return out


def _write_performance(_writer, states, res, rf=R_F):
    """
    Write 'Table III' and 'Table IV' in the published layout.

    One panel per state, stacked. Columns are the observed allocation, then
    each reference allocation beside its difference from the observed, so a
    reader compares down a pair rather than across the sheet.
    """
    try:
        data = performance_frames(states, res, rf=rf)
    except ImportError:
        print("SKIPPED Tables III and IV: frontier_segments is not importable.")
        return

    union = _union_order(res['order'][a] for a in states)
    wrows = union + ['Other']
    panels = ['Panel A', 'Panel B', 'Panel C', 'Panel D']
    D = '\u0394'

    def header(ws, r, year):
        ws.cell(r, 3, year)
        ws.cell(r + 1, 3, 'Allocation')
        for j, num in enumerate(_REF_NUM):
            ws.cell(r + 1, 4 + 2 * j, num)
            ws.cell(r + 1, 5 + 2 * j, D)

    def pair(ws, r, c, val, obs, fmt):
        """A reference value and its difference from the observed allocation."""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            ws.cell(r, c, '-')
            ws.cell(r, c + 1, '-')
            return
        ws.cell(r, c, val).number_format = fmt
        if obs is None or (isinstance(obs, float) and np.isnan(obs)):
            ws.cell(r, c + 1, '-')
        else:
            ws.cell(r, c + 1, val - obs).number_format = fmt

    # ── Table III ───────────────────────────────────────────────────────────
    ws = _writer.book.create_sheet('Table III')
    _writer.sheets['Table III'] = ws
    ws.cell(1, 2, 'Table III: State Tax Portfolio Absolute Performance Measures')
    r = 3
    for p, (abb, cfg) in zip(panels, states.items()):
        d = data[abb]
        ws.cell(r, 2, f"{p}: {cfg['name']}")
        header(ws, r, d['year'])
        r += 2
        for i, (lbl, fmt) in enumerate((('Growth rate', '0.00'),
                                        ('Standard Deviation', '0.00'),
                                        ('Sharpe', '0.00'))):
            ws.cell(r, 2, lbl)
            ws.cell(r, 3, d['obs_moments'][i]).number_format = fmt
            for j, col in enumerate(d['cols']):
                pair(ws, r, 4 + 2 * j,
                     None if col is None else col['moments'][i],
                     d['obs_moments'][i], fmt)
            r += 1
        ws.cell(r, 3, 'Weights')
        r += 1
        for code in wrows:
            ws.cell(r, 2, cat_label(code))
            held = code in d['obs_w']
            if held:
                ws.cell(r, 3, d['obs_w'][code]).number_format = '0.0'
            else:
                ws.cell(r, 3, '-')
            for j, col in enumerate(d['cols']):
                pair(ws, r, 4 + 2 * j,
                     None if (col is None or not held) else col['w'][code],
                     d['obs_w'].get(code), '0.0')
            r += 1
        r += 2

    # ── Table IV ────────────────────────────────────────────────────────────
    ws = _writer.book.create_sheet('Table IV')
    _writer.sheets['Table IV'] = ws
    ws.cell(1, 2,
            'Table IV: State Tax Portfolio Quasi-Relative Performance Measures')
    qlabels = ['\u03b3^r', '\u03b3^\u03c3', '\u03b3^Sharpe',
               '\u03c1^r_\u03c3o', '\u03c1^\u03c3_ro']
    r = 3
    for p, (abb, cfg) in zip(panels, states.items()):
        d = data[abb]
        ws.cell(r, 2, f"{p}: {cfg['name']}")
        header(ws, r, d['year'])
        r += 2
        for i, lbl in enumerate(qlabels):
            if i == 3:
                r += 1                       # the published gap before rho
            ws.cell(r, 2, lbl)
            ws.cell(r, 3, d['obs_quasi'][i]).number_format = '0.0'
            for j, col in enumerate(d['cols']):
                pair(ws, r, 4 + 2 * j,
                     None if col is None else col['quasi'][i],
                     d['obs_quasi'][i], '0.0')
            r += 1
        r += 1
        ws.cell(r, 2, 'Dissimilarity')
        ws.cell(r, 3, 0.0).number_format = '0.0'
        for j, col in enumerate(d['cols']):
            # Dissimilarity is already a difference from the observed
            # allocation, so it has no delta of its own.
            if col is None:
                ws.cell(r, 4 + 2 * j, '-')
            else:
                ws.cell(r, 4 + 2 * j, col['diss']).number_format = '0.0'
        r += 3

    for name in ('Table III', 'Table IV'):
        w = _writer.sheets[name]
        w.column_dimensions['B'].width = 42
        w.column_dimensions['C'].width = 11
        note = max(c.row for col in w.iter_cols(min_col=2, max_col=2)
                   for c in col if c.value is not None) + 2
        w.cell(note, 2,
               'Columns are the six reference allocations in the order '
               'Figure II numbers them: ' +
               '; '.join(f'{n} {t}' for n, t in zip(_REF_NUM, _REF_WHAT)) + '.')
        w.cell(note + 1, 2,
               "Each reference is shown beside its difference from the "
               "observed allocation. A '-' marks a source the state does not "
               "hold separately, or a measure that does not exist for that "
               "reference.")
    print('Wrote Tables III and IV')


# Row order of Table V, as the published table stacks it: the three
# percentile measures, then the two domination shares, then their own
# percentiles. Each key is what relative_performance returns it under.
_REL_ROWS = [('P\u207b_r(w\u2092)',   'P_r_minus'),
             ('P\u207a_\u03c3(w\u2092)',  'P_sigma_plus'),
             ('P\u207b_SR(w\u2092)',  'P_sharpe_minus'),
             None,                                   # published gap
             ('A(w\u2092)',            'A_i'),
             ('F(w\u2092)',            'F_i'),
             None,                                   # published gap
             ('Q_A(w\u2092)',          'Q_A'),
             ('Q_F(w\u2092)',          'Q_F')]

_REL_KEY = [
    ('P\u207b_r(w\u2092)',  'Percentile of observed growth among feasible allocations'),
    ('P\u207a_\u03c3(w\u2092)',
     'Inverse percentile of observed standard deviation among feasible allocations'),
    ('P\u207b_SR(w\u2092)', 'Percentile of observed Sharpe ratio among feasible allocations'),
    ('A(w\u2092)',  'Proportion of feasible allocations that strictly dominate the '
                 'observed allocation'),
    ('F(w\u2092)',  'Proportion of feasible allocations that are strictly dominated by '
                 'the observed allocation'),
    ('Q_A(w\u2092)', 'Reverse percentile of A(w\u2092) among feasible allocations: '
                 'high Q_A is low A, so high is near the frontier'),
    ('Q_F(w\u2092)', 'Percentile of F(w\u2092) among feasible allocations'),
]


def relative_frames(states, res, rf=R_F, n_points=None, method='sobol',
                    verbose=True):
    """
    Build Table V for a group: the relative performance measures of §3.4.

    Where Table IV places an allocation against the frontier, these place it
    against the whole feasible set -- the share of long-only allocations it
    beats, the share that strictly dominate it, and where those shares
    themselves fall in their own distributions.

    Every measure is a proportion of one reference population: the
    allocations of an unscrambled Sobol point set on the weight simplex.
    Each is a count of the allocations meeting its condition -- nothing is
    integrated. `method='sobol'` is what holds the three P measures to that
    same population; the package's 'analytic' alternative computes them by
    convex-hull volume and Gauss-Legendre quadrature instead, which belongs
    in an appendix cross-check rather than in these panels.

    Returns {abb: {'year', 'obs', 'cols', 'M'}} where 'obs' and each entry of
    'cols' is a dict keyed by the seven measure names, already in percent.
    'cols' runs over the six reference allocations in the construction order
    the rest of the tables and Figure II use.
    """
    import frontier_segments.frontier_segments as fs

    out = {}
    for abb, cfg in states.items():
        mu = np.asarray(res['mu'][abb], dtype=float)
        Sigma = np.asarray(res['sigma'][abb], dtype=float)
        w_o = np.asarray(res['w'][abb], dtype=float)
        cloud = fs.compute_cloud(mu, Sigma)
        kw = {} if n_points is None else {'n_points': n_points}
        rp = fs.relative_performance(cloud, w_o, rf=rf, reference=True,
                                     method=method, verbose=False, **kw)
        keys = [k for _, k in (x for x in _REL_ROWS if x)]
        out[abb] = {
            'year': cfg['start_year'],
            'obs': {k: _pct(rp[k]) for k in keys},
            'cols': [{k: _pct(c[k]) for k in keys}
                     for c in rp['reference_columns']],
            'M': rp['M'],
            # The measured step from M/4 to M allocations, and the point
            # set's own P_r_minus against the one value that is known in
            # closed form. The set is unscrambled and seedless, so nothing is
            # sampled: these are measured errors, not standard errors.
            'convergence': rp['convergence'],
            'gauge': rp['sobol_gauge']['gap'],
        }
        if verbose:
            print(f"  Table V {abb}: {rp['M']:,} allocations, "
                  f"Q_A step {rp['convergence']['Q_A']:.1e}")
    return out


def _write_relative(_writer, states, res, rf=R_F, n_points=None,
                    method='sobol'):
    """
    Write 'Table V' in the published layout.

    One panel per state, columns the observed allocation then each reference
    allocation beside its difference from the observed, and the key beneath.
    """
    try:
        data = relative_frames(states, res, rf=rf, n_points=n_points,
                               method=method)
    except ImportError:
        print('SKIPPED Table V: frontier_segments is not importable.')
        return

    panels = ['Panel A', 'Panel B', 'Panel C', 'Panel D']
    D = '\u0394'
    ws = _writer.book.create_sheet('Table V')
    _writer.sheets['Table V'] = ws
    ws.cell(1, 2, 'Table V: State Tax Portfolio Relative Performance Measures')

    r = 3
    for p, (abb, cfg) in zip(panels, states.items()):
        d = data[abb]
        ws.cell(r, 2, f"{p}: {cfg['name']}")
        ws.cell(r, 3, d['year'])
        ws.cell(r + 1, 3, 'Allocation')
        for j, num in enumerate(_REL_NUMS := _REF_NUM):
            ws.cell(r + 1, 4 + 2 * j, num)
            ws.cell(r + 1, 5 + 2 * j, D)
        r += 2
        for row in _REL_ROWS:
            if row is None:
                r += 1               # the published gap between measure blocks
                continue
            lbl, key = row
            obs = d['obs'][key]
            ws.cell(r, 2, lbl)
            ws.cell(r, 3, obs).number_format = '0.0'
            for j, col in enumerate(d['cols']):
                v = col[key]
                if v is None:
                    ws.cell(r, 4 + 2 * j, '-')
                    ws.cell(r, 5 + 2 * j, '-')
                else:
                    ws.cell(r, 4 + 2 * j, v).number_format = '0.0'
                    ws.cell(r, 5 + 2 * j, v - obs).number_format = '0.0'
            r += 1
        r += 2

    # ── source, note and key ────────────────────────────────────────────────
    yr = {abb: (cfg['start_year'], cfg['end_year']) for abb, cfg in states.items()}
    span = '; '.join(f"{states[a]['name']} {y0}-{y1}" for a, (y0, y1) in yr.items())
    Ms = '; '.join(f"{states[a]['name']} {data[a]['M']:,}" for a in states)
    r += 1
    ws.cell(r, 2, 'Source: Quarterly Summary of State & Local Tax Revenue '
                  '(US Census Bureau).')
    ws.cell(r + 1, 2,
            'Note: Returns are the arithmetic average annual growth rate over '
            f'{span}. Standard deviation is calculated from quarterly '
            'year-over-year growth rates. The Sharpe ratio assumes a zero '
            f'risk-free rate. Deltas are the difference relative to the '
            f"{data[next(iter(states))]['year']} allocation.")
    # Every measure here is a proportion of the same reference population:
    # the allocations of an unscrambled Sobol point set on the weight
    # simplex. Each is a count of the allocations meeting its condition --
    # nothing is integrated, and no quadrature is involved. Unscrambled and
    # seedless, so the counts are bit-identical on every run.
    ws.cell(r + 2, 2,
            f'All seven measures are proportions of one reference population: '
            f'the allocations of an unscrambled Sobol point set on the weight '
            f'simplex ({Ms} allocations). Each measure counts the allocations '
            f'meeting its condition. The point set carries no seed and is not '
            f'scrambled, so the counts are reproducible exactly.')
    gaps = '; '.join(
        f"{states[a]['name']} {data[a]['convergence']['Q_A']:.1e}"
        for a in states)
    ws.cell(r + 3, 2,
            'Measured, not a sampling bound: going from a quarter of the '
            f'allocations to all of them moves Q_A by {gaps}. The point set '
            'is deterministic, so there is no sampling variance to report.')
    r += 5
    ws.cell(r, 2, 'Key:')
    r += 1
    for n, t in zip(_REF_NUM, _REF_WHAT):
        ws.cell(r, 2, f'{n.rstrip(")")}: {t}')
        r += 1
    r += 1
    for lbl, t in _REL_KEY:
        ws.cell(r, 2, f'{lbl}: {t}')
        r += 1

    ws.column_dimensions['B'].width = 42
    ws.column_dimensions['C'].width = 11
    print('Wrote Table V')


# Table VI reads DOWN in Q_A and so UP in A: Q_A(w) is a reverse percentile,
# the share of allocations whose A is at least this one's, so a HIGH Q_A is
# a SMALL A. Q_A = 90 is the allocation beaten by nine tenths of the set,
# which puts its A near the floor.
_QA_ROWS = [90, 80, 70, 60, 50, 40, 30, 20, 10]


def dominating_frames(states, res, n_points=None, verbose=True):
    """
    Build Table VI for a group: the distribution of A(w) over the feasible set.

    Tables IV and V score one allocation. This describes the population those
    scores are read against -- A(w) evaluated at EVERY allocation in the
    Sobol point set, summarised by its Q_A quantiles and its moments.

    Returns {abb: {'q': {Q_A: A percent}, 'stats': {...}, 'M': int}}.

    The moments are population moments, not sample estimates: the point set
    is the reference population by construction, not a draw from one, so
    there is nothing to correct a denominator for. Kurtosis is excess
    (normal = 0).
    """
    import frontier_segments.frontier_segments as fs

    out = {}
    for abb in states:
        mu = np.asarray(res['mu'][abb], dtype=float)
        Sigma = np.asarray(res['sigma'][abb], dtype=float)
        cloud = fs.compute_cloud(mu, Sigma)
        M = fs._SOBOL_DEFAULT if n_points is None else n_points
        _m, M = fs._sobol_pow2(M)
        r_vec, sig_vec = fs._sobol_moments(len(mu), M, mu, cloud['chol_L'],
                                           verbose=False)
        A_all, _F = fs._a_f_lattice(r_vec, sig_vec)
        del r_vec, sig_vec, _F
        A = A_all * 100.0

        # Q_A = q means "q percent of allocations have A this big or
        # bigger", so the A sitting at that rank is A's own (100 - q)th
        # percentile.
        qs = np.quantile(A, [1.0 - q / 100.0 for q in _QA_ROWS])
        d = A - A.mean()
        sd = float(np.sqrt((d ** 2).mean()))
        out[abb] = {
            'q': dict(zip(_QA_ROWS, (float(v) for v in qs))),
            'stats': {
                'Minimum': float(A.min()),
                'Maximum': float(A.max()),
                'Mean': float(A.mean()),
                'Standard Deviation': sd,
                'Skewness': float((d ** 3).mean() / sd ** 3) if sd > 0 else 0.0,
                'Kurtosis': float((d ** 4).mean() / sd ** 4 - 3.0) if sd > 0 else 0.0,
            },
            'M': int(M),
        }
        del A, A_all, d
        if verbose:
            print(f"  Table VI {abb}: {M:,} allocations, "
                  f"mean A {out[abb]['stats']['Mean']:.2f}%")
    return out


_VI_STATS = ['Minimum', 'Maximum', 'Mean', 'Standard Deviation',
             'Skewness', 'Kurtosis']


def _write_dominating(_writer, states, res, n_points=None):
    """Write 'Table VI' in the published layout: states across, Q_A down."""
    try:
        data = dominating_frames(states, res, n_points=n_points)
    except ImportError:
        print('SKIPPED Table VI: frontier_segments is not importable.')
        return

    ws = _writer.book.create_sheet('Table VI')
    _writer.sheets['Table VI'] = ws
    ws.cell(1, 2, 'Table VI: Distribution of Dominating Portfolios, A(w)')

    # One column per state, headed by its name over the measure it holds.
    for j, (abb, cfg) in enumerate(states.items()):
        ws.cell(3, 3 + j, cfg['name'])
        ws.cell(4, 3 + j, 'A(w)')
    ws.cell(4, 2, 'Q_A(w)')

    r = 5
    for q in _QA_ROWS:
        ws.cell(r, 2, q)
        for j, abb in enumerate(states):
            ws.cell(r, 3 + j, data[abb]['q'][q]).number_format = '0.00'
        r += 1

    r += 1
    ws.cell(r, 2, 'Statistics')
    r += 1
    for name in _VI_STATS:
        ws.cell(r, 2, name)
        for j, abb in enumerate(states):
            ws.cell(r, 3 + j, data[abb]['stats'][name]).number_format = '0.00'
        r += 1
    ws.cell(r, 2, 'N')
    for j, abb in enumerate(states):
        ws.cell(r, 3 + j, data[abb]['M']).number_format = '#,##0'

    r += 2
    ws.cell(r, 2, 'Source: Quarterly Summary of State & Local Tax Revenue '
                  '(US Census Bureau).')
    Ms = {data[a]['M'] for a in states}
    ws.cell(r + 1, 2,
            ('The number of Sobol observations for both states is '
             f'{Ms.pop():,}.' if len(Ms) == 1 else
             'Sobol observations: '
             + '; '.join(f"{states[a]['name']} {data[a]['M']:,}" for a in states)
             + '.'))
    ws.cell(r + 2, 2,
            'Q_A(w) is a reverse percentile: the share of feasible '
            'allocations whose A is at least as large, so a high Q_A is a '
            'low A and the row Q_A = 90 holds A near its floor. Higher is '
            'better, as for every other measure here. Moments are '
            'population moments over the point set; kurtosis is excess.')
    ws.column_dimensions['B'].width = 24
    for j in range(len(states)):
        ws.column_dimensions[chr(ord('C') + j)].width = 13
    print('Wrote Table VI')


def table_vii_frames():
    """
    Table VII: the observed 2010 allocation of every state in each stability
    overlap, with that allocation's own growth, standard deviation and Sharpe
    ratio.

    Unlike Tables I-VI this spans two panels on two different windows, and a
    state appears in both when it belongs to both overlaps. The panels share
    one row list -- the union of every held category across both, in Census
    T-code order -- so a state that folds a source into its 'Other' leaves
    that row blank rather than shifting the rows beneath it.

    Returns (panels, rows) where panels is {label: {abb: {...}}} and rows is
    the shared list of category codes ending in 'Other'.
    """
    panels = {}
    for lbl, grp in STATES_VII.items():
        res = vii[lbl]
        cols = {}
        for abb in grp:
            mu = np.asarray(res['mu'][abb], dtype=float)
            Sg = np.asarray(res['sigma'][abb], dtype=float)
            w = np.asarray(res['w'][abb], dtype=float)
            r = float(mu @ w)
            sd = float(np.sqrt(max(w @ Sg @ w, 0.0)))
            cols[abb] = {
                'name': grp[abb]['name'],
                'growth': r * 100.0,
                'sd': sd * 100.0,
                'sharpe': (r - R_F) / sd if sd > 0 else float('nan'),
                'w': dict(zip(res['order'][abb], w * 100.0)),
            }
        panels[lbl] = cols

    rows = _union_order(vii[l]['order'][a]
                        for l, g in STATES_VII.items() for a in g) + ['Other']
    return panels, rows


def _vii_obs_note():
    """
    The observation count behind every Table VII / VIII panel.

    Growth is an average over annual percent changes and the covariance comes
    from quarterly year-over-year changes, so the two counts differ and both
    belong in the note. Every state in a panel shares its window, so each
    count is a panel-level fact; if that ever stops being true the sentence
    says so rather than quoting one state's number for all of them.
    """
    bits = []
    for lbl, grp in STATES_VII.items():
        res = vii[lbl]
        ann = {len(res['chg_years'][a]) for a in grp}
        qtr = {res['qtr_pch'][a].shape[1] for a in grp}
        ns = len(grp)
        a = str(ann.pop()) if len(ann) == 1 else '/'.join(map(str, sorted(ann)))
        q = str(qtr.pop()) if len(qtr) == 1 else '/'.join(map(str, sorted(qtr)))
        bits.append(f'{lbl}, {ns} states, {a} annual changes and {q} '
                    f'quarterly year-over-year changes per source')
    return 'Observations: ' + '; '.join(bits) + '.'


def _vii_header(ws, panels, title):
    """
    The two-panel frame Tables VII and VIII share: title, a merged window
    heading per panel, then one underlined state name per column with a blank
    spacer column between panels.

    Both tables call this so their columns cannot drift apart -- a reader
    lines Table VIII up against Table VII column by column.

    Returns {panel label: (first column, last column)}.
    """
    from openpyxl.styles import Font, Alignment, Border, Side
    under = Font(underline='single')
    centre = Alignment(horizontal='center')
    rule = Border(bottom=Side(style='thin'))

    ws.cell(1, 1, title).font = Font(bold=True)

    col, spans = 3, {}
    for lbl, cols in panels.items():
        start = col
        for abb in cols:
            c = ws.cell(3, col, cols[abb]['name'])
            c.font = under
            c.alignment = centre
            col += 1
        spans[lbl] = (start, col - 1)
        ws.merge_cells(start_row=2, start_column=start,
                       end_row=2, end_column=col - 1)
        h = ws.cell(2, start, lbl)
        h.alignment = centre
        col += 1                      # spacer

    for lbl, (a, b) in spans.items():
        for j in range(a, b + 1):
            ws.cell(2, j).border = rule

    ws.column_dimensions['A'].width = 42
    for a, b in spans.values():
        for j in range(a, b + 1):
            ws.column_dimensions[ws.cell(1, j).column_letter].width = 11
    return spans


def _write_table_vii(_writer):
    """Write 'Table VII' in the template layout: panels across, sources down."""
    from openpyxl.styles import Font, Alignment

    panels, rows = table_vii_frames()
    ws = _writer.book.create_sheet('Table VII')
    _writer.sheets['Table VII'] = ws
    spans = _vii_header(ws, panels,
                        'Table VII: 2010 State Tax Portfolio Absolute '
                        'Performance Measures')
    right = Alignment(horizontal='right')

    def _put(r, label, key, fmt):
        ws.cell(r, 1, label).alignment = right
        for lbl, cols in panels.items():
            j = spans[lbl][0]
            for abb in cols:
                ws.cell(r, j, cols[abb][key]).number_format = fmt
                j += 1

    _put(4, 'Growth rate', 'growth', '0.00')
    _put(5, 'Standard Deviation', 'sd', '0.00')
    _put(6, 'Sharpe', 'sharpe', '0.000')

    w_hdr = ws.cell(8, 1, 'Weights')
    w_hdr.alignment = right
    w_hdr.font = Font(underline='single')

    r = 9
    for code in rows:
        ws.cell(r, 1, cat_label(code)).alignment = right
        for lbl, cols in panels.items():
            j = spans[lbl][0]
            for abb in cols:
                v = cols[abb]['w'].get(code)
                if v is not None:
                    ws.cell(r, j, v).number_format = '0.00'
                j += 1
        r += 1

    r += 1
    ws.cell(r, 1, 'Source: Quarterly Summary of State & Local Tax Revenue '
                  '(US Census Bureau).')
    ws.cell(r + 1, 1, _vii_obs_note())
    ws.cell(r + 2, 1,
            'Each panel is one statutory stability overlap held at its common '
            'window, so every column in a panel covers the same years. States '
            'in both overlaps appear twice, with categories reselected for '
            'each window. Growth, standard deviation and weights are percent; '
            'the Sharpe ratio is a ratio and assumes a zero risk-free rate. '
            'Growth and standard deviation are those of the observed 2010 '
            'allocation itself. A blank weight means the state folds that '
            "source into its 'Other' rather than holding it separately.")
    print('Wrote Table VII')


def table_viii_frames():
    """
    Table VIII: the quasi-relative measures of Table IV, for the observed 2010
    allocation of every state in the two stability overlaps.

    Table IV scores one state against the six reference allocations. This
    reports only the observed allocation's own five measures, so the columns
    are states rather than references and Table VIII lines up with Table VII
    column for column.

    Returns {panel label: {abb: {'name': str, 'quasi': (5 floats)}}}.
    """
    import frontier_segments.frontier_segments as fs

    panels = {}
    for lbl, grp in STATES_VII.items():
        res = vii[lbl]
        cols = {}
        for abb in grp:
            mu = np.asarray(res['mu'][abb], dtype=float)
            Sigma = np.asarray(res['sigma'][abb], dtype=float)
            w_o = np.asarray(res['w'][abb], dtype=float)
            cloud = fs.compute_cloud(mu, Sigma)
            q = fs.quasi_relative_performance(cloud, w_o, sd=True, rf=R_F,
                                              verbose=False)
            cols[abb] = {
                'name': grp[abb]['name'],
                'quasi': (_pct(q['gamma_r']), _pct(q['gamma_sigma']),
                          _pct(q['gamma_sharpe']), _pct(q['rho_r']),
                          _pct(q['rho_sigma'])),
            }
        panels[lbl] = cols
    return panels


def _write_table_viii(_writer):
    """Write 'Table VIII': Table IV's measures in Table VII's two-panel frame."""
    from openpyxl.styles import Alignment
    try:
        panels = table_viii_frames()
    except ImportError:
        print('SKIPPED Table VIII: frontier_segments is not importable.')
        return

    ws = _writer.book.create_sheet('Table VIII')
    _writer.sheets['Table VIII'] = ws
    spans = _vii_header(ws, panels,
                        'Table VIII: 2010 State Tax Portfolio Quasi-relative '
                        'Performance Measures')
    right = Alignment(horizontal='right')

    # Same order and the same published gap before rho as Table IV.
    labels = ['\u03b3^r', '\u03b3^\u03c3', '\u03b3^Sharpe',
              '\u03c1^r_\u03c3o', '\u03c1^\u03c3_ro']
    r = 4
    for i, lbl in enumerate(labels):
        if i == 3:
            r += 1                       # the published gap before rho
        ws.cell(r, 1, lbl).alignment = right
        for plbl, cols in panels.items():
            j = spans[plbl][0]
            for abb in cols:
                ws.cell(r, j, cols[abb]['quasi'][i]).number_format = '0.0'
                j += 1
        r += 1

    r += 1
    ws.cell(r, 1, 'Source: Quarterly Summary of State & Local Tax Revenue '
                  '(US Census Bureau).')
    ws.cell(r + 1, 1, _vii_obs_note())
    ws.cell(r + 2, 1,
            'Returns are arithmetic average annual growth. Standard deviation '
            'is calculated from quarterly year-over-year growth rates. The '
            'Sharpe ratio assumes a zero risk-free rate. All five measures '
            'are percentages of the observed 2010 allocation against the '
            'efficient frontier, not against the feasible set: gamma compares '
            'the allocation with the best attainable growth, standard '
            'deviation and Sharpe ratio, and rho places it within the range '
            'available at its own standard deviation, and at its own growth. '
            'Columns match Table VII.')
    print('Wrote Table VIII')


def table_ix_frames(n_points=None, method='sobol', verbose=True):
    """
    Table IX: the relative measures of Table V, for the observed 2010
    allocation of every state in the two stability overlaps.

    Table V scores one state against the six reference allocations. This
    reports only the observed allocation, so the columns are states and the
    sheet lines up with Tables VII and VIII column for column.

    reference=False: the six reference allocations are not wanted here, and
    skipping them avoids six extra frontier solves and six sweeps over the
    point set per state. The Sobol work that sets A, F, Q_A and Q_F is
    unchanged, so the numbers are identical to Table V's observed column.

    Returns ({panel label: {abb: {...}}}, M) with M the shared point count.
    """
    import frontier_segments.frontier_segments as fs

    keys = [k for _, k in (x for x in _REL_ROWS if x)]
    panels, Ms = {}, set()
    for lbl, grp in STATES_VII.items():
        cols = {}
        for abb in grp:
            mu = np.asarray(vii[lbl]['mu'][abb], dtype=float)
            Sigma = np.asarray(vii[lbl]['sigma'][abb], dtype=float)
            w_o = np.asarray(vii[lbl]['w'][abb], dtype=float)
            cloud = fs.compute_cloud(mu, Sigma)
            kw = {} if n_points is None else {'n_points': n_points}
            rp = fs.relative_performance(cloud, w_o, rf=R_F, reference=False,
                                         method=method, verbose=False, **kw)
            cols[abb] = {'name': grp[abb]['name'],
                         'v': {k: _pct(rp[k]) for k in keys},
                         'conv': rp['convergence']['Q_A']}
            Ms.add(rp['M'])
            if verbose:
                print(f"  Table IX {lbl} {abb}: {rp['M']:,} allocations, "
                      f"Q_A step {rp['convergence']['Q_A']:.1e}")
        panels[lbl] = cols
    return panels, Ms


def _write_table_ix(_writer, n_points=None, method='sobol'):
    """Write 'Table IX': Table V's measures in Table VII's two-panel frame."""
    from openpyxl.styles import Alignment
    try:
        panels, Ms = table_ix_frames(n_points=n_points, method=method)
    except ImportError:
        print('SKIPPED Table IX: frontier_segments is not importable.')
        return

    ws = _writer.book.create_sheet('Table IX')
    _writer.sheets['Table IX'] = ws
    spans = _vii_header(ws, panels,
                        'Table IX: 2010 State Tax Portfolio Relative '
                        'Performance Measures')
    right = Alignment(horizontal='right')

    r = 4
    for row in _REL_ROWS:
        if row is None:
            r += 1                       # the published gaps
            continue
        label, key = row
        ws.cell(r, 1, label).alignment = right
        for plbl, cols in panels.items():
            j = spans[plbl][0]
            for abb in cols:
                ws.cell(r, j, cols[abb]['v'][key]).number_format = '0.0'
                j += 1
        r += 1

    r += 1
    ws.cell(r, 1, 'Source: Quarterly Summary of State & Local Tax Revenue '
                  '(US Census Bureau).')
    pts = (f'{Ms.pop():,}' if len(Ms) == 1
           else '/'.join(f'{m:,}' for m in sorted(Ms)))
    ws.cell(r + 1, 1,
            f'The number of Sobol observations for every state is {pts}. '
            + _vii_obs_note())
    ws.cell(r + 2, 1,
            'All seven measures are proportions of one reference population: '
            'the allocations of an unscrambled Sobol point set on the weight '
            'simplex, each a count of the allocations meeting its condition. '
            'The point set carries no seed and is not scrambled, so the '
            'counts reproduce exactly. The Sharpe ratio assumes a zero '
            'risk-free rate. Q_A is a reverse percentile: a high Q_A is a '
            'low A, so higher is better throughout. Columns match Tables VII '
            'and VIII.')
    print('Wrote Table IX')


def export_group(states, res, out_path, with_performance=False,
                 table_vii=False):
    """
    Write one workbook per group: a 'Table I' sheet and a 'Table II' sheet in
    the published layouts, then a sheet per state holding that state's inputs
    in columns with its covariance matrix below.

    `with_performance` adds Tables III to VI: the absolute and
    quasi-relative measures against the six reference allocations, the
    relative measures against the whole feasible set, and the distribution
    of A(w) over that set. They are written only for
    the primary group, which is the one given the full treatment; computing
    them needs frontier_segments, and the export says so and carries on if it
    is not importable.

    `table_vii` writes the Table VII, VIII and IX sheets -- the stability
    overlaps held at their common windows, absolute then quasi-relative then
    relative -- IN PLACE OF Tables I and II. Table IX puts a Sobol point set
    through every one of the fourteen columns, so it dominates the runtime
    of this export. Those two describe
    the group as STATES_SECONDARY defines it, one window per state, which is
    not the grouping Table VII reports, so carrying them alongside it would
    put two different windows for the same state in one workbook under the
    same heading.
    """
    # A workbook open in Excel is locked against writing. That must not break
    # the import: these modules are run by drivers (the figure and applied-
    # methods scripts) that only want mu, Sigma and w, and the person reading
    # the previous export should not have to close it first.
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'a+b'):
            pass
    except PermissionError:
        print(f"SKIPPED {out_path.name}: open in Excel, so it could not be "
              f"rewritten. Close it and rerun to refresh.")
        return

    with pd.ExcelWriter(out_path, engine='openpyxl') as _writer:
        if table_vii:
            _write_table_vii(_writer)
            _write_table_viii(_writer)
            _write_table_ix(_writer)
        else:
            _write_table_i(_writer, states, res)

        tii = None if table_vii else table_ii(states, res)
        if tii is not None:
            tii.to_excel(_writer, sheet_name='Table II',
                         startrow=1, startcol=1, na_rep='-')
            ws = _writer.sheets['Table II']
            ws.cell(1, 2, 'Table II: State Tax Revenue Source Growth and Volatility')
            # na_rep fills the MultiIndex header's empty corner cells too; clear them
            ws.cell(row=2, column=2).value = None
            ws.cell(row=3, column=2).value = None
            # Published layout: the asset rows end with 'Other', then a gap, then
            # 'Total' -- the whole portfolio, not one of its assets.
            ws.insert_rows(4 + len(tii))
            for row in ws.iter_rows(min_row=4, max_row=5 + len(tii), min_col=3):
                for c in row:
                    c.number_format = '0.000'
            ws.column_dimensions['B'].width = 40

        for abb in states:
            inputs, sigma = state_table(res, abb)
            n = len(inputs)
            inputs.to_excel(_writer, sheet_name=abb,
                            startrow=1, startcol=0, na_rep='')
            sigma.to_excel(_writer, sheet_name=abb,
                           startrow=n + 4, startcol=0)
            ws = _writer.sheets[abb]
            ws.cell(1, 1, f'inputs_{abb}')
            ws.cell(n + 4, 1, f'sigma_{abb}')
            for row in ws.iter_rows(min_row=3, min_col=2):
                for c in row:
                    c.number_format = '0.000000'
            ws.column_dimensions['A'].width = 12

        if with_performance:
            _write_performance(_writer, states, res)
            _write_relative(_writer, states, res)
            _write_dominating(_writer, states, res)

        # The table sheets are created after the per-state ones, so put them
        # back in reading order: Table I, II, III, IV, V, then the states.
        book = _writer.book
        tabs = [w for w in book._sheets if str(w.title).startswith('Table ')]
        rest = [w for w in book._sheets if w not in tabs]
        roman = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6,
                 'VII': 7, 'VIII': 8, 'IX': 9}
        tabs.sort(key=lambda w: roman.get(str(w.title).split()[-1], 99))
        book._sheets = tabs + rest

    print(f"\nExported arrays to {out_path}")



# ── 9. Table I: tax sources by state ─────────────────────────────────────────
_POP_CANDIDATES = (HERE / "nst-est2020int-pop.xlsx",
                   HERE / "data" / "nst-est2020int-pop.xlsx")
POP_PATH = next((p for p in _POP_CANDIDATES if p.exists()), _POP_CANDIDATES[0])


def _population_thousands(state_names, year):
    """
    Resident population in thousands, from the Census REVISED intercensal
    estimates (nst-est2020int-pop.xlsx) sitting beside this script.

    These are the post-2020-census revisions, not the contemporaneous vintage
    estimates FRED served as FLPOP/GAPOP. The two differ slightly -- Florida
    2013 is 19,502.9 here against 19,551.7 from FRED, a quarter of a percent --
    because the intercensal series is reconciled against the 2020 count. The
    revised figures are used deliberately.

    Returns NaN for any state or year it cannot supply rather than failing --
    the table is still usable without it.
    """
    try:
        raw = pd.read_excel(POP_PATH, sheet_name=0, header=None)
    except Exception:
        return {s: float('nan') for s in state_names}

    hdr = raw.iloc[3]                       # row carrying the year labels
    col = None
    for j, v in hdr.items():
        if pd.notna(v) and int(v) == int(year):
            col = j
            break
    if col is None:
        return {s: float('nan') for s in state_names}

    names = raw.iloc[:, 0].astype(str).str.lstrip('.').str.strip()
    out = {}
    for s in state_names:
        hit = raw[names == s]
        out[s] = float(hit.iloc[0, col]) / 1000.0 if len(hit) else float('nan')
    return out


def table_i(state_names, year=2013, target=90.0, selection=None):
    """
    Table I for any set of states, built from the data rather than transcribed.

    Panel A  every tax category's share of that state's total tax revenue in
             `year`, as a percent. Categories a state does not levy appear as
             0.0, not as a blank -- the zero is a real datum (Florida has no
             individual income tax) and carries through to the portfolio
             weights unchanged.

    Panel B  the consolidated view. Each state's categories are ranked by
             share and the largest prefix whose cumulative share does not
             exceed `target` is kept. Panel B's ROWS are the union of those
             per-state selections, so both columns are reported on the same
             set of sources and are comparable.

             Each COLUMN is still that state's own consolidation. A union row
             the state did not itself select shows 0.0, and its revenue stays
             inside that state's 'Other'. So a state's 'Other' is identical to
             what it would be if the state were tabulated alone, and adding or
             removing other states never moves it -- only the number of rows
             changes.

             One consequence worth knowing when reading the output: a 0.0 in
             Panel B means 'not held separately by this state', which is not
             the same as 'this state levies none'. Georgia shows 0.0 for Motor
             Vehicles License because Georgia did not select it, though Georgia
             does collect 1.8% there; Panel A carries the true share.

    `selection`, if given, maps a state name to the category codes it holds
    separately, overriding the ranking rule for that state. Pass it when the
    table must agree with portfolio arrays built under a different rule;
    omit it to reproduce the published table.

    Returns a dict with 'panel_a', 'panel_b', 'totals', 'selected' (the
    per-state prefix) and 'omitted' (each state's largest excluded category,
    which is what the table's note reports).
    """
    # `year` may be one year for every state, or a mapping state -> year.
    # Per-state years matter because category selection is fixed at each
    # state's own start year and a group can mix start years. Each column is
    # then that state's own consolidation at its own base year, which is also
    # the year its portfolio weights come from.
    yr_of = ({s: int(year[s]) for s in state_names} if isinstance(year, dict)
             else {s: int(year) for s in state_names})
    missing = [s for s in state_names
               if not len(raw_full[(raw_full['state'] == s)
                                   & (raw_full['year'] == yr_of[s])])]
    if missing:
        raise ValueError(f"no data for: {[(s, yr_of[s]) for s in missing]}")

    labels, shares, totals, selected, omitted = {}, {}, {}, {}, {}
    for s in state_names:
        sub = raw_full[(raw_full['state'] == s) & (raw_full['year'] == yr_of[s])]
        total = float(sub.loc[sub['cat_tax'] == 'TOTAL', 'rev'].sum())
        cats = sub[sub['cat_tax'] != 'TOTAL']
        sh = cats.groupby('cat_tax')['rev'].sum() / total * 100.0
        labels.update(cats.drop_duplicates('cat_tax')
                          .set_index('cat_tax')['cat_str'].to_dict())
        shares[s] = sh
        totals[s] = total

        ranked = sh.sort_values(ascending=False)
        if selection is not None and s in selection:
            # Caller supplied the realized category list -- used when this
            # table has to agree with portfolio arrays built under a different
            # rule (the portfolio code takes the prefix NEAREST to `target`,
            # which can overshoot it, and folds non-positive categories into
            # 'Other'). Reorder it by share so the table still reads largest
            # first.
            keep = [c for c in ranked.index if c in set(selection[s])]
        else:
            cum = ranked.cumsum()
            keep = list(cum[cum <= target].index)
        selected[s] = keep
        rest = ranked.drop(keep)
        omitted[s] = (rest.index[0], float(rest.iloc[0])) if len(rest) else (None, 0.0)

    panel_a = pd.DataFrame(shares).fillna(0.0)
    # Census T-code order, which is also the order the published table uses
    panel_a = panel_a.reindex(sorted(panel_a.index))
    panel_a.index = [f"{c}  {labels.get(c, c).split(maxsplit=1)[-1]}"
                     for c in panel_a.index]

    union = _union_order(selected[s] for s in state_names)
    rows = {}
    for s in state_names:
        own = set(selected[s])
        # A union row the state did NOT select shows 0.0 for that state and its
        # revenue stays inside that state's 'Other'. Each column is therefore
        # exactly the state's own consolidation -- its 'Other' is what it would
        # be if the state were tabulated alone, and does not move when other
        # states are added or removed. The union only decides which rows exist.
        col = [float(shares[s].get(c, 0.0)) if c in own else 0.0 for c in union]
        rows[s] = col + [100.0 - sum(col)]
    panel_b = pd.DataFrame(
        rows, index=[labels.get(c, c).split(maxsplit=1)[-1] for c in union] + ['Other'])

    pops = {s: _population_thousands([s], yr_of[s])[s] for s in state_names}
    one_year = len(set(yr_of.values())) == 1
    pre = f'{next(iter(yr_of.values()))} ' if one_year else 'Start-Year '
    idx = [f'{pre}Total Tax Revenue ($Millions)', f'{pre}Population (Thousands)']
    data = {s: [totals[s], pops[s]] for s in state_names}
    if not one_year:
        # The group mixes start years, so name each column's base year rather
        # than implying a single cross-section.
        idx.insert(0, 'Base Year')
        for s in state_names:
            data[s].insert(0, float(yr_of[s]))
    tot = pd.DataFrame(data, index=idx)

    return {'panel_a': panel_a, 'panel_b': panel_b, 'totals': tot,
            'selected': selected, 'omitted': omitted, 'union': union,
            'labels': labels, 'years': yr_of}


def print_table_i(state_names, year=2013, target=90.0):
    """Table I in the published layout."""
    t = table_i(state_names, year, target)
    w = max(58, max(len(i) for i in t['panel_a'].index) + 2)
    fmt = lambda df: df.to_string(float_format=lambda v: f'{v:.1f}',
                                  col_space=9, justify='right')
    print(f"Table I: State Tax Revenue Sources in {year}")
    print(f"Panel A: Tax Sources by State, Percent")
    print(fmt(t['panel_a']))
    print()
    print(fmt(t['totals']))
    print()
    print("Panel B: Consolidated Tax Sources by State, Percent")
    print(fmt(t['panel_b']))
    print()
    print(f"Note: Panel B keeps, for each state independently, the largest "
          f"categories whose cumulative")
    print(f"share does not exceed {target:g}% of that state's total revenue; "
          f"the rest is collected into")
    print("'Other'. Rows are the union across states, so a 0.0 means the state "
          "did not hold that")
    print("source separately -- its revenue is inside that state's 'Other', "
          "and Panel A carries the")
    print("true share. Each state's 'Other' is therefore unchanged by which "
          "other states appear.")
    print("Source: Quarterly Summary of State & Local Tax Revenue (US Census "
          "Bureau); population from")
    print("the Census revised intercensal estimates, not FRED.")
    for s in state_names:
        c, v = t['omitted'][s]
        if c is not None:
            print(f"  largest omitted for {s}: "
                  f"{t['labels'].get(c, c).split(maxsplit=1)[-1]} at {v:.1f}%")
    return t


# ── 10. Workbook export ──────────────────────────────────────────────────────
# Runs last: export_group writes a Table I sheet, so it needs table_i() from
# section 9 to already be defined.
if EXPORT_NP:
    OUT_DIR.mkdir(exist_ok=True)
    export_group(STATES_PRIMARY,   primary,   OUT_DIR / 'tax_portfolio_arrays_primary.xlsx',
                 with_performance=True)
    export_group(STATES_SECONDARY, secondary,
                 OUT_DIR / 'tax_portfolio_arrays_secondary.xlsx',
                 table_vii=True)
