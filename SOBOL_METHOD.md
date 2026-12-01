# The Sobol method in `frontier_segments`

**Handoff note. Written 2026-10-14 against `d7b6f0b`, version 2.0.0, working tree clean.**

How `A_i`, `F_i`, `Q_A` and `Q_F` are computed, why the method is what it is,
and the things that are easy to get wrong about it.

---

## 1. What computes what

Three different methods, chosen by the geometry of each region. Do not assume
one covers all of them.

| measure | region | method | status |
|---|---|---|---|
| `P_r_minus` | half-space ∩ simplex (a **polytope**) | exact volume, convex hull | **exact** |
| `P_sigma_plus`, `P_sharpe_minus` | simplex minus an ellipsoid interior — **one smooth boundary** | conical product rule (Stroud 1971 §2.4): Duffy map + Gauss-Jacobi | converged; ~2e-5 at N≤7, ~5e-4 at N=8-9 |
| `A_i`, `F_i`, `Q_A`, `Q_F` | half-space ∩ ellipsoid interior ∩ simplex — **two intersecting boundaries, corners, slivers** | exact 2-D dominance counting over a Sobol point set | ~1e-5..1e-4 levels, ~1e-4..6e-4 for `Q_A` |

The progression is exact → smooth-quadrature → point set, each step taken only
when the previous tool stops working. A half-space through a simplex has an
exact volume algorithm; adding one curved boundary costs exactness but
Gauss-Legendre still converges at K=7; adding a *second* boundary that
intersects the first produces corners and arbitrarily thin regions, and GL's
polynomial assumption breaks.

`method="sobol"` on `relative_performance` recomputes all three P measures from
the point set instead, as a cross-check. `A_i`/`F_i`/`Q_A`/`Q_F` come from Sobol
either way — that argument does not control them.

---

## 2. Code map

```
_SOBOL_DEFAULT = 1 << 22      # 4,194,304 points
_SOBOL_CHUNK   = 1 << 19      # points materialized at once

_sobol_pow2(n_points)                  -> (m, 2**m), floored at 2**10
_sobol_block(N, start, n)              -> (n, N) simplex points
_sobol_moments(N, M, mu, chol_L, ...)  -> (r, sigma) for the first M points
_a_f_lattice(r_vec, sig_vec)           -> A(w), F(w) for EVERY point, O(M log M)
_a_f_point(r_vec, sig_vec, r_p, sig_p) -> A, F for one arbitrary portfolio
_dominance_counts / _count_smaller_before  -> the merge-based sweep underneath
```

**Naming wart:** `_a_f_lattice` and `_a_f_point` still say "lattice". They are
point-set agnostic — they count whatever `(r, sigma)` pairs they are handed —
and the lattice they were named for no longer exists. Rename on the next pass
that touches them; do not read anything into the names.

---

## 3. Why Sobol

### The integrand is two-dimensional regardless of N

`A(w) = 1{r(w) > r_o and sigma(w) < sigma_o}`, with `r = w·mu` and
`sigma^2 = w'Sigma w`. The indicator is **constant on the level sets of
(r, sigma)**, so

```
A_i = ∫∫ 1{r > r_o, sigma < sigma_o} · p(r, sigma) dr dsigma
```

where `p` is the joint density of `(r, sigma)` induced by `w ~ Uniform(Δ)`.
Two dimensions, always. N only changes what `p` looks like.

This is the single most load-bearing fact about the method. Most of what
follows is a consequence of it.

### Sobol's projections are good; a grid's are not

A Sobol sequence is a **(t,m,s)-net in base 2**: for every way of splitting the
cube into dyadic boxes of volume `2**(t-m)`, each box holds exactly its share
of points. It stratifies in *every* dyadic pattern at once, where a uniform
grid stratifies in exactly one. Crucially, that makes its **low-dimensional
projections** well distributed — and our integrand only ever sees a 2-D
projection. An N-asset grid projected onto the `(r, sigma)` plane clumps badly.

Discrepancy does not explain the observed performance: Sobol's bound is
`(log M)^d / M`, which is vacuous at d=8 and M=262k. **Effective dimension**
does. The problem behaves like a 2-D one, where error runs about `M**(-1/2)`
for a discontinuous integrand — `~6e-4` at M=262k, matching what was measured.

### Not Monte Carlo

Unscrambled Sobol. No seed, no randomness, bit-identical on every run, forever.
Verified: block decomposition is invariant to chunk size, and the first `M/4`
points are a strict prefix of the first `M`.

If a referee calls it sampling, the answer is the validation table in §6 — it
is measured against two quantities whose true values are known independently.

---

## 4. The simplex map

Take `d = N-1` Sobol coordinates, sort them, take successive gaps:

```
u sorted  ->  w = (u_1, u_2 - u_1, ..., 1 - u_last)
```

Spacings of sorted uniforms are exactly `Dirichlet(1,...,1)`, i.e. **exactly
uniform on the (N-1)-simplex**. No rejection, no normalization.

Two caveats worth carrying:

- **Sorting is a non-smooth transform.** It degrades the net structure, so the
  dyadic guarantees do not transfer to the simplex intact. The measured
  results are the evidence it degrades acceptably, not a proof.
- **The first Sobol point is the origin**, which maps to a simplex vertex. One
  point out of M; left in place deliberately.

Points are generated in blocks of `_SOBOL_CHUNK` and discarded — only `r` and
`sigma` are retained, so peak memory is two float64 vectors plus one block, not
the `(M, N)` weight matrix.

---

## 5. The dominance sweep

`A(w_i) = #{j : r_j > r_i and sigma_j < sigma_i} / M` is a 2-D dominance count.
Naively that is O(M^2) and needs an M×M boolean — 1.8e13 entries at M=4.2e6.
`_count_smaller_before` does it in **O(M log M)** by bottom-up vectorized merge
counting, so every point's `A` falls out of one sorted pass.

Ties are self-handling: sorting `r` descending with `sigma` descending as the
secondary key means no earlier member of an equal-`r` group has strictly
smaller `sigma`, so equal-`r` pairs contribute nothing and strict dominance
needs no separate bookkeeping. `F` is `A` under `(r, sigma) -> (-r, -sigma)`,
so one kernel serves both.

`w_o` and the reference allocations are **not members of the point set** —
they are exact critical-line objects — so they are scored against it by
`_a_f_point` in O(M). A point set measures a distribution; it cannot locate a
frontier. Nothing in the method reads a reference allocation off the points.

---

## 6. Error reporting

Every `relative_performance` call returns:

```python
result["M"]            # Sobol points actually used
result["convergence"]  # |stat(M) - stat(M/4)| for each statistic
result["sobol_gauge"]  # point-set P_r_minus vs its exactly known value
```

**`convergence`** is a measured step, **not a bound**. There is no sampling
variance to quote because nothing is sampled. It is nearly free: the first
`M/4` points are a strict prefix, so it costs an extra sweep but no extra
point generation — about 25%.

**`sobol_gauge`** compares the point set's own `P_r_minus` against the exact
convex-hull value. A directly measured error on a comparable region, for one
extra comparison.

Both are exported. The secondary workbook gains `M`, `err_A_i`, `err_F_i`,
`err_Q_A`, `err_Q_F`, `gauge_P_r_minus`; the primary workbook gains a
`convergence` sheet.

### Validation that justified the switch

Measured against independently known values — exact convex-hull `P_r_minus`,
converged quadrature `P_sigma_plus` — at a **smaller** point count than the
lattice it replaced:

| state | N | lattice (~900k pts) | Sobol (262k pts) |
|---|---|---|---|
| GA | 5 | +0.0066 / −0.0027 | −0.00008 / −0.00002 |
| LA | 7 | +0.0146 / −0.0241 | +0.00015 / −0.00012 |
| IL | 8 | −0.0274 / +0.0161 | −0.00045 / −0.00016 |
| NJ | 9 | −0.0167 / **+0.1504** | +0.00012 / +0.00039 |

New Jersey's lattice `P_sigma_plus` was wrong by 15 percentage points.

### Accuracy at the default M = 2**22

Levels converge to 1e-5..1e-4 at every N tested (5 through 9); `Q_A` to
1e-4..6e-4. Cost is 70–105 s per state. `M = 2**24` buys roughly another 5× on
`Q_A` for 4–5× the time.

`Q_A` is a **rank**, so it amplifies level error by the local density of the
`A` distribution — about 5× here. That is far short of the percentage-point
swings the old quadrature produced, but it is why `Q_A`'s convergence step is
consistently larger than `A_i`'s.

---

## 7. Traps

- **`n_points` is rounded DOWN to a power of two.** Sobol's net property holds
  on full `2**m` blocks. Passing 1,000,000 gives you 524,288.
- **`method` controls only the P measures.** It does not switch `A`/`F`/`Q`.
- **`n_quad_p` is a ceiling, not a floor.** Nodes per dimension is the largest
  K with `K**(N-2) <= n_quad_p`, capped at 64. An earlier version used
  `max(3, round(budget**(1/d)))`, which could round *up* past the budget and
  then refuse to go below 3 — at N=20 that demanded 3**18 nodes, a 56 GB grid,
  whatever budget was asked for.
- **Containment warnings are expected at ~1e-5.** `F ⊆ {sigma > sigma_o}`
  requires `F_i <= P_sigma_plus`, but `F_i` comes from the point set and
  `P_sigma_plus` from quadrature. A residual at 1e-5 measures the gap between
  two estimators, not a defect. Under the old lattice this violation reached
  **0.142**; it is now ~3.7e-5. `_check_containment` warns and never raises.
- **The pipeline is parallel across states, not within one.** The bottleneck is
  `argsort` (~0.85 s per 4.2e6 at N=9 against 2.4 s for the whole moment
  generation), and NumPy's sort is single-threaded. Generating Sobol points is
  ~3% of runtime, so threading it is worthless. Use
  `examples/parallel_runner.py`, whose worker count is capped by **memory**,
  not cores.
- **The package is an editable install.** It used to be a hand-copied file in
  site-packages and silently served a stale module twice. Keep it editable.

---

## 7a. Citations for the quadrature

**`P_r_minus`** is exact: vertex enumeration of the half-space-clipped simplex
(every vertex of the intersection is an original vertex or lies on an edge,
true because a simplex is a simple polytope), then convex-hull volume. The
volume step is Qhull via `scipy.spatial.ConvexHull`:

> Barber, C.B., Dobkin, D.P., Huhdanpaa, H.T. (1996). "The Quickhull Algorithm
> for Convex Hulls." *ACM TOMS* 22(4), 469-483.

A closed form exists and is NOT used: for w ~ Dirichlet(1,...,1) the density of
mu'w is a B-spline with knots mu_i (Curry-Schoenberg; "B-splines as shadows of
simplices"), so the CDF is a divided difference of the truncated power
function. Faster and more citable, but numerically delicate when the mu_i are
close together. Validate against `_p_r_plus` before swapping.

**`P_sigma_plus` / `P_sharpe_minus`** use the conical product rule:

> Stroud, A.H. (1971). *Approximate Calculation of Multiple Integrals.*
> Prentice-Hall. §2.4 "The n-Simplex", pp. 28-31.

The same map is called *collapsed coordinates* in the spectral-element
literature, and *the Duffy transform* after Duffy (1982), though his paper is
about removing vertex singularities and ours has none -- cite Stroud for the
construction and mention Duffy only as the name.

**Gauss-Jacobi vs Gauss-Legendre.** Switched to Gauss-Jacobi 2026-10-14 to
match Stroud exactly and for ~25% speed at d=7. It is NOT an accuracy win at
the default budget: mean |error| against Sobol across six states is 4.23e-4
for GL and 4.28e-4 for GJ. GJ is clearly better only at K = 5..8, which the
production budget is past.

---

## 8. Do not rebuild these

The README's **"Approaches that were tried and rejected"** section records
quadrature for A/F, the uniform lattice, three evaluation-reduction schemes
(line-wise closed-form classification, face certification, branch-and-bound),
and the staggered-lattice family — each with the measurement that ruled it out.
Read it before proposing an optimization; several of those looked obviously
correct on paper and delivered nothing or less than nothing against a
vectorized sweep.

The short version: the sweep's ~1 µs per point on contiguous arrays is very
hard to beat with structured reasoning in Python, and the structural savings
available were ~2.5× at N=9 before interpreter overhead.
