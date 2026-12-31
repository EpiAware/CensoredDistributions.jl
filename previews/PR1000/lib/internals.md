# Internal Documentation

Documentation for `CensoredDistributions`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`CensoredDistributions._BatchedPrimaryConditional`](#CensoredDistributions._BatchedPrimaryConditional)
- [`CensoredDistributions._SecondaryConditional`](#CensoredDistributions._SecondaryConditional)
- [`CensoredDistributions._SharedPrimaryConditional`](#CensoredDistributions._SharedPrimaryConditional)
- [`CensoredDistributions._ShiftedDelayCore`](#CensoredDistributions._ShiftedDelayCore)
- [`Base.rand`](#Base.rand)
- [`CensoredDistributions._batched_ccdf`](#CensoredDistributions._batched_ccdf)
- [`CensoredDistributions._batched_cdf`](#CensoredDistributions._batched_cdf)
- [`CensoredDistributions._ccdf_ad_safe`](#CensoredDistributions._ccdf_ad_safe)
- [`CensoredDistributions._cdf_ad_safe`](#CensoredDistributions._cdf_ad_safe)
- [`CensoredDistributions._check_dist`](#CensoredDistributions._check_dist)
- [`CensoredDistributions._collect_unique_boundaries`](#CensoredDistributions._collect_unique_boundaries)
- [`CensoredDistributions._compute_boundary_ccdfs`](#CensoredDistributions._compute_boundary_ccdfs)
- [`CensoredDistributions._compute_boundary_cdfs`](#CensoredDistributions._compute_boundary_cdfs)
- [`CensoredDistributions._compute_pdfs_with_cache`](#CensoredDistributions._compute_pdfs_with_cache)
- [`CensoredDistributions._dist_eltype`](#CensoredDistributions._dist_eltype)
- [`CensoredDistributions._initial_mean`](#CensoredDistributions._initial_mean)
- [`CensoredDistributions._initial_quantile`](#CensoredDistributions._initial_quantile)
- [`CensoredDistributions._insupport`](#CensoredDistributions._insupport)
- [`CensoredDistributions._logcdf_ad_safe`](#CensoredDistributions._logcdf_ad_safe)
- [`CensoredDistributions._lookup_boundary_cdf`](#CensoredDistributions._lookup_boundary_cdf)
- [`CensoredDistributions._params`](#CensoredDistributions._params)
- [`CensoredDistributions._partype`](#CensoredDistributions._partype)
- [`CensoredDistributions._score`](#CensoredDistributions._score)
- [`Distributions.ccdf`](#Distributions.ccdf-Tuple{CensoredDistributions.CensoringIndicator,%20NamedTuple{(:value,%20:censored)}})
- [`Distributions.ccdf`](#Distributions.ccdf-Tuple{PrimaryConditional,%20Real})
- [`Distributions.ccdf`](#Distributions.ccdf-Tuple{CensoredDistributions.CensoringIndicator,%20Real})
- [`Distributions.cdf`](#Distributions.cdf)
- [`Distributions.logccdf`](#Distributions.logccdf-Tuple{CensoredDistributions.CensoringIndicator,%20Real})
- [`Distributions.logccdf`](#Distributions.logccdf-Tuple{PrimaryConditional,%20Real})
- [`Distributions.logccdf`](#Distributions.logccdf-Tuple{CensoredDistributions.CensoringIndicator,%20NamedTuple{(:value,%20:censored)}})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{CensoredDistributions.CensoringIndicator,%20NamedTuple{(:value,%20:censored)}})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{ExponentiallyTilted,%20Real})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{PrimaryConditional,%20Real})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{CensoredDistributions.CensoringIndicator,%20Real})
- [`Distributions.logpdf`](#Distributions.logpdf)
- [`Distributions.pdf`](#Distributions.pdf)
- [`Statistics.mean`](#Statistics.mean-Tuple{CensoredDistributions.Latent})
- [`Statistics.mean`](#Statistics.mean-Tuple{ExponentiallyTilted})
- [`Statistics.median`](#Statistics.median-Tuple{ExponentiallyTilted})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{PrimaryConditional,%20Real})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{ExponentiallyTilted,%20Real})
- [`Statistics.std`](#Statistics.std-Tuple{ExponentiallyTilted})
- [`Statistics.var`](#Statistics.var-Tuple{ExponentiallyTilted})
- [`StatsAPI.loglikelihood`](#StatsAPI.loglikelihood-Tuple{CensoredDistributions.CensoringIndicator,%20NamedTuple{(:values,%20:censored)}})
- [`StatsAPI.loglikelihood`](#StatsAPI.loglikelihood-Tuple{CensoredDistributions.CensoringIndicator,%20NamedTuple{(:value,%20:censored)}})

## Internal API

CensoredDistributions._BatchedPrimaryConditional

```julia
struct _BatchedPrimaryConditional{DS<:(AbstractVector), PS<:(AbstractVector)} <: Distributions.Distribution{Distributions.Multivariate, Distributions.Continuous}
```

Internal multivariate distribution backing the batched `PrimaryConditional(dists, ps)`. Holds the per-record distributions `dists` and their realised primaries `ps` (equal length); users build it through the public `PrimaryConditional` constructor, not directly.

---

**Fields**
- `dists::AbstractVector`

- `ps::AbstractVector`

CensoredDistributions._SecondaryConditional

```julia
struct _SecondaryConditional{D, E, M, B, I, P<:Real, Z} <: Distributions.Distribution{Distributions.Univariate, Distributions.Continuous}
```

The distribution of the observed time under a `double_interval_censored` pipeline given a realised primary `p`: the continuous total `p + delay` truncated to `[lower, upper]` and interval-censored on the absolute grid. Scored with `logpdf`/`rand` (no closed-form `cdf`/`quantile`) and scaled by the pipeline truncation constant so the joint over `p` integrates to the analytic `double_interval_censored` marginal. A `nothing` `interval` is the truncated-only continuous case.

Fields `delay`, `primary_event`, `method`, `lower`, `upper`, `interval`, `p`, `logZ`. Always carries a truncation or an interval; the bare untruncated case is a `_ShiftedDelayCore` instead.

---

**Fields**
- `delay::Any`

- `primary_event::Any`

- `method::Any`

- `lower::Any`

- `upper::Any`

- `interval::Any`

- `p::Real`

- `logZ::Any`

CensoredDistributions._SharedPrimaryConditional

```julia
struct _SharedPrimaryConditional{D, PS<:(AbstractVector)} <: Distributions.Distribution{Distributions.Multivariate, Distributions.Continuous}
```

```julia
_SharedPrimaryConditional
```

Internal multivariate distribution backing `PrimaryConditional(d, ps)`: one censored distribution `d` shared by every record, each observed delay scored against its own primary in `ps`. Users build it through the public `PrimaryConditional` constructor, not directly.

---

**Fields**
- `dist::Any`

- `ps::AbstractVector`

CensoredDistributions._ShiftedDelayCore

```julia
struct _ShiftedDelayCore{D, S} <: Distributions.Distribution{Distributions.Univariate, Distributions.Continuous}
```

Internal continuous secondary of a bare primary-censored conditional: the delay shifted by the primary, so `logpdf(y) == logpdf(delay, y - shift)` with support `y > shift + minimum(delay)`. Fields `delay` and `shift` (the realised primary).

---

**Fields**
- `delay::Any`

- `shift::Any`

CensoredDistributions._batched_ccdf

```julia
_batched_ccdf(dist, xs::AbstractVector) -> Any

```

```julia
_batched_ccdf(dist, xs)
```

The survival function of `dist` at each of the sorted, non-empty boundaries `xs`, equal to `_ccdf_ad_safe(dist, x)` at each point. A Gamma uniform-window primary-censored law shares work between adjacent windows, and a truncated uniform-window law reads its survival function from the batched untruncated CDF, as Distributions' `ccdf(::Truncated, x)` does.

CensoredDistributions._batched_cdf

```julia
_batched_cdf(dist, xs::AbstractVector) -> Any

```

```julia
_batched_cdf(dist, xs)
```

The CDF of `dist` at each of the sorted, non-empty interior boundaries `xs`, equal to `_cdf_ad_safe(dist, x)` at each point. A uniform-window primary-censored law, or one truncated, is evaluated in one batched call that shares work between adjacent windows.

CensoredDistributions._ccdf_ad_safe

```julia
_ccdf_ad_safe(
    d::Distributions.UnivariateDistribution,
    x::Real
) -> Any

```

```julia
_ccdf_ad_safe(d, x::Real)
```

Route `UnivariateDistribution` values through `EpiAwareADTools.ccdf_ad_safe` and fall back to `Distributions.ccdf` for duck-typed distributions.

CensoredDistributions._cdf_ad_safe

```julia
_cdf_ad_safe(
    d::Distributions.UnivariateDistribution,
    x::Real
) -> Any

```

```julia
_cdf_ad_safe(d, x::Real)
```

Route `UnivariateDistribution` values through `EpiAwareADTools.cdf_ad_safe` and fall back to `Distributions.cdf` for duck-typed distributions.

CensoredDistributions._check_dist

```julia
_check_dist(d) -> Any
_check_dist(d, name::AbstractString) -> Any

```

```julia
_check_dist(d, name::AbstractString = "dist")
```

Validate that `d` is a distribution-like object rather than a scalar `Number` or `AbstractArray`, which would otherwise pass duck-typed bounds via `Base` or `Statistics` fallbacks.

CensoredDistributions._collect_unique_boundaries

```julia
_collect_unique_boundaries(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

```julia
_collect_unique_boundaries(d::IntervalCensored, x::AbstractVector)
```

Collect all unique interval boundaries needed for vectorised PDF computation.

Returns a sorted vector of unique boundaries with appropriate type promotion. The boundaries are functions of the (constant) lags and the interval spec, not the distribution's AD parameters, so AD rules mark this non-differentiable (the `unique`/sort internals are never traced); see the AD extensions.

CensoredDistributions._compute_boundary_ccdfs

```julia
_compute_boundary_ccdfs(
    d::CensoredDistributions.IntervalCensored,
    boundaries::AbstractVector,
    cdf_values::AbstractVector
) -> Any

```

```julia
_compute_boundary_ccdfs(d::IntervalCensored, boundaries, cdf_values)
```

Evaluate the survival function at each boundary whose cached CDF is above one half, returning a vector parallel to `boundaries`. Masses in the upper tail difference these, since the CDFs there round to one. Other boundaries hold `1 - cdf`, which is never used for a mass.

CensoredDistributions._compute_boundary_cdfs

```julia
_compute_boundary_cdfs(
    d::CensoredDistributions.IntervalCensored,
    boundaries::AbstractVector
) -> Any

```

```julia
_compute_boundary_cdfs(d::IntervalCensored, boundaries)
```

Evaluate the boundary CDF once per unique boundary, returning a vector parallel to the sorted unique `boundaries`. Masses are then differences of these values, as primarycensored's `dprimarycensored` evaluates the CDF once on a grid and differences it (https://primarycensored.epinowcast.org/reference/dprimarycensored.html). The interior boundaries are evaluated in one call to `_batched_cdf`, which for a uniform primary event shares the delay CDF between adjacent windows, following Jessica Cox's WrenOpt in JuliaBayes/Wren.jl.

`cdf_ad_safe` keeps the `Gamma` path differentiable. CDF values keep their natural type so the AD tangent is not stripped. Boundaries at or below `minimum(dist)` / at or above `maximum(dist)` get the literal `0` / `1` (typed via `partype`) instead of an evaluation, mirroring the scalar [`pdf`](/lib/internals#Distributions.pdf) guard; evaluating `cdf_ad_safe` at a degenerate boundary (e.g. `LogNormal` at `0`) would poison the reverse sweep with a `-Inf`/`NaN` adjoint.

CensoredDistributions._compute_pdfs_with_cache

```julia
_compute_pdfs_with_cache(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real},
    boundaries::AbstractVector,
    cdf_values::AbstractVector
) -> Any
_compute_pdfs_with_cache(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real},
    boundaries::AbstractVector,
    cdf_values::AbstractVector,
    ccdf_values::AbstractVector
) -> Any

```

```julia
_compute_pdfs_with_cache(d, x, boundaries, cdf_values[, ccdf_values])
```

Compute PDFs efficiently using the cached boundary CDFs held in the parallel arrays `boundaries` (sorted, unique) and `cdf_values`. Masses in the upper tail use `ccdf_values`, from [`_compute_boundary_ccdfs`](/lib/internals#CensoredDistributions._compute_boundary_ccdfs) by default.

Uses the same boundary case handling as the scalar method.

CensoredDistributions._dist_eltype

```julia
_dist_eltype(_::Type{D}) -> Any

```

```julia
_dist_eltype(::Type{D}) where {D}
```

Return `eltype(D)` when defined specifically, mapping `Any` (default for minimal duck types) to `Float64`.

CensoredDistributions._initial_mean

```julia
_initial_mean(
    d::Distributions.UnivariateDistribution
) -> Any

```

```julia
_initial_mean(d)
```

Compute an initial location estimate for `d`, using `mean(d)` for `UnivariateDistribution` and support bounds otherwise.

CensoredDistributions._initial_quantile

```julia
_initial_quantile(
    d::Distributions.UnivariateDistribution,
    p::Real
) -> Any

```

```julia
_initial_quantile(d, p::Real)
```

Compute an initial quantile guess for `d` at probability `p`, using `quantile(d, p)` for `UnivariateDistribution` and `ConvolvedDistributions.cdf_bracket_quantile` otherwise.

CensoredDistributions._insupport

```julia
_insupport(
    d::Distributions.UnivariateDistribution,
    x::Real
) -> Any

```

```julia
_insupport(d, x::Real)
```

Check whether `x` is in the support of `d`, falling back to `minimum(d) <= x <= maximum(d)` when a duck-typed distribution omits `Distributions.insupport`.

CensoredDistributions._logcdf_ad_safe

```julia
_logcdf_ad_safe(
    d::Distributions.UnivariateDistribution,
    x::Real
) -> Any

```

```julia
_logcdf_ad_safe(d, x::Real)
```

Route `UnivariateDistribution` values through `EpiAwareADTools.logcdf_ad_safe` and fall back to `Distributions.logcdf` for duck-typed distributions.

CensoredDistributions._lookup_boundary_cdf

```julia
_lookup_boundary_cdf(
    boundaries::AbstractVector,
    cdf_values::AbstractVector,
    b
) -> Any

```

```julia
_lookup_boundary_cdf(boundaries, cdf_values, b)
```

Look up the cached CDF for boundary `b` in the sorted, unique `boundaries` vector via `searchsortedfirst`, returning the matching `cdf_values` entry. The concretely-typed parallel arrays plus an index lookup keep the boundary CDF cache type-stable so the AD tangent is tracked through it.

CensoredDistributions._params

```julia
_params(d::Distributions.Distribution) -> Any

```

```julia
_params(d)
```

Return `Distributions.params(d)`, or `()` for zero-field duck types that do not define `params`.

CensoredDistributions._partype

```julia
_partype(d::Distributions.Distribution) -> Any

```

```julia
_partype(d)
```

Infer the floating-point parameter element type of `d` without falling back to `Float64` on parametric duck-typed distributions carrying `Float32` or dual numbers.

CensoredDistributions._score

```julia
_score(
    f,
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Select the censored branch (`dist` itself) or the exact branch (`dist` unwrapped one level via [`get_dist`](/lib/public#ConvolvedDistributions.get_dist-Tuple{CensoredDistributions.PrimaryCensored})) for a joint observation `(value, censored)`, then apply scoring function `f` to the chosen distribution and value.

`censored` is data carried alongside the observation, not a model parameter, so branching on it is safe under every AD backend the package supports - no differentiated quantity is inspected by the branch.

Distributions.ccdf

```julia
ccdf(d::PrimaryConditional, y::Real) -> Any

```

Complementary cumulative distribution function of the observed time given the primary `p` (bare secondary only; the interval/truncation pipeline scores via `logpdf`).

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.ccdf

```julia
ccdf(
    d::CensoredDistributions.CensoringIndicator,
    x::Real
) -> Any

```

Score a scalar observation as the censored (bounded) contribution, exactly as `dist` itself would score it.

See also: [`logccdf`](/lib/internals#Distributions.logccdf-Tuple{PrimaryConditional,%20Real})

Distributions.ccdf

```julia
ccdf(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a joint observation `(value, censored)`: the complementary cumulative probability under `dist` itself when `censored` is `true`, or under `get_dist(dist)` otherwise.

See also: [`logccdf`](/lib/internals#Distributions.logccdf-Tuple{PrimaryConditional,%20Real})

Distributions.cdf

```julia
cdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the cumulative distribution function, `P(Y <= x)`.

Each interval's mass sits on its start, so the CDF at `x` is the underlying CDF at the end of the interval containing `x`. It agrees with the sum of [`pdf`](/lib/internals#Distributions.pdf) over the interval starts up to `x`.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

Compute the cumulative distribution function at each value of `x`.

Each value equals the scalar [`cdf`](/lib/internals#Distributions.cdf). The underlying CDF is evaluated once per unique interval end, in one batched call, as primarycensored's `dprimarycensored` evaluates the CDF once on a grid. For a uniform primary event the delay CDF is also shared between adjacent windows, following Jessica Cox's WrenOpt in JuliaBayes/Wren.jl.

See also: [`pdf`](/lib/internals#Distributions.pdf)

```julia
cdf(d::PrimaryConditional, y::Real) -> Any

```

Cumulative distribution function of the observed time given the primary `p` (bare secondary only; the interval/truncation pipeline scores via `logpdf`).

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the cumulative distribution function.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real}), [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(
    d::CensoredDistributions.CensoringIndicator,
    x::Real
) -> Any

```

Score a scalar observation as the censored (bounded) contribution, exactly as `dist` itself would score it.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a joint observation `(value, censored)`: the cumulative probability under `dist` itself when `censored` is `true`, or under `get_dist(dist)` otherwise.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(d::UnivariateDistribution, x::Real)
```

Evaluate the cumulative probability at `x`.

See also [`ccdf`](/lib/internals#Distributions.ccdf-Tuple{PrimaryConditional,%20Real}), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real}), and [`logccdf`](/lib/internals#Distributions.logccdf-Tuple{PrimaryConditional,%20Real}).

```julia
cdf(d::ConvolvedDistributions.Convolved, x::Real) -> Any

```

Compute the cumulative distribution function.

Routes through [`convolved_cdf`](@ref) analytical fast path where a component pair collapses (`d1 + d2` names a distribution) or a component-specific method exists, otherwise AD-safe numeric quadrature. Any number of components is handled uniformly – there is no separate two-component-only path.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(
    d::ConvolvedDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute the CDF for a vector of evaluation points, analytically where [`convolved_cdf`](@ref) has an exact route, otherwise in one batched composite-quadrature pass.

Each numeric point is integrated over the same window the scalar path picks, on a shared panel grid whose nodes and integration-component density are evaluated once and reused across points, plus small per-point end-correction integrals. Batched and scalar numeric results therefore agree to well within ~1e-8 (typically near machine precision) for batches spanning up to ~40x point ranges; extreme spans (100x and beyond) stay within ~1e-6. See the FAQ.

See also: [`cdf`](/lib/internals#Distributions.cdf)

```julia
cdf(d::ConvolvedDistributions.Difference, z::Real) -> Any

```

Compute the cumulative distribution function.

Uses the analytic `Normal`-`Normal` difference where it applies, otherwise AD-safe numeric quadrature of $\int F_X(z + y) f_Y(y)\,\mathrm{d}y$.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(d::ConvolvedDistributions.Product, z::Real) -> Any

```

Compute the cumulative distribution function.

Uses the analytic `LogNormal`-`LogNormal` product where it applies, otherwise AD-safe numeric quadrature of $\int F_X(z / y) f_Y(y)\,\mathrm{d}y$ in its survival form $F_Y(u) - \int \bar{F}_X(z / y) f_Y(y)\,\mathrm{d}y$, which stays accurate when `Y`'s density diverges at zero (shape below one).

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(d::ConvolvedDistributions.Ratio, z::Real) -> Any

```

Compute the cumulative distribution function.

Uses the analytic ratio where one applies, otherwise AD-safe numeric quadrature split into the `Y > 0` / `Y < 0` branches (see the `Ratio` docstring's _Density and CDF computation_ section).

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
cdf(d::ConvolvedDistributions.Compound, z::Real) -> Any

```

Compute the cumulative distribution function.

Uses the analytic thinning closed form where one applies, otherwise the exact lattice recursion (`Discrete`-typed) or the exact mixture of `n`-fold closed forms (`Continuous`-typed); see the `Compound` docstring's _Density and CDF computation_ section. Carries the atom at zero: `cdf(d, 0) == pdf(count, 0)`.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

Distributions.logccdf

```julia
logccdf(d::PrimaryConditional, y::Real) -> Any

```

Log complementary cumulative distribution function.

See also: [`ccdf`](/lib/internals#Distributions.ccdf-Tuple{PrimaryConditional,%20Real})

Distributions.logccdf

```julia
logccdf(
    d::CensoredDistributions.CensoringIndicator,
    x::Real
) -> Any

```

Score a scalar observation as the censored (bounded) contribution, exactly as `dist` itself would score it.

See also: [`ccdf`](/lib/internals#Distributions.ccdf-Tuple{PrimaryConditional,%20Real})

Distributions.logccdf

```julia
logccdf(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a joint observation `(value, censored)`: the log complementary cumulative probability under `dist` itself when `censored` is `true`, or under `get_dist(dist)` otherwise.

See also: [`ccdf`](/lib/internals#Distributions.ccdf-Tuple{PrimaryConditional,%20Real})

Distributions.logcdf

```julia
logcdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the log cumulative distribution function.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.logcdf

```julia
logcdf(d::PrimaryConditional, y::Real) -> Any

```

Log cumulative distribution function.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.logcdf

```julia
logcdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the log cumulative distribution function.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.logcdf

```julia
logcdf(
    d::CensoredDistributions.CensoringIndicator,
    x::Real
) -> Any

```

Score a scalar observation as the censored (bounded) contribution, exactly as `dist` itself would score it.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.logcdf

```julia
logcdf(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a joint observation `(value, censored)`: the log cumulative probability under `dist` itself when `censored` is `true`, or under `get_dist(dist)` otherwise.

See also: [`cdf`](/lib/internals#Distributions.cdf)

StatsAPI.loglikelihood

```julia
loglikelihood(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:values, :censored)}
) -> Any

```

Score a table of joint observations `(values, censored)`, one record per index: the sum of each record's single-observation log density.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

StatsAPI.loglikelihood

```julia
loglikelihood(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a single joint observation `(value, censored)` as a log-likelihood (identical to [`logpdf`](/lib/internals#Distributions.logpdf) for a single record).

Distributions.logpdf

```julia
logpdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the log probability mass for the interval containing `x`.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
logpdf(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

Compute log probability masses for an array of values using optimised PDF computation.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
logpdf(
    d::CensoredDistributions.Latent,
    x::AbstractVector
) -> Any

```

Joint log density of a [`latent`](/lib/public#CensoredDistributions.latent) record `x = [primary, observed]`: the primary prior density plus the [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional) of the observed time given the primary, `logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)`. The labelled `NamedTuple` `(primary = ..., observed = ...)` is also accepted.

To score observed times against known primaries, use [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional)`(d, p)` (one record) or `PrimaryConditional(d, ps)` (many records sharing `d`).

See also: [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional), [`rand`](/lib/internals#Base.rand)

```julia
logpdf(d::PrimaryConditional, y::Real) -> Any

```

Log density of the observed time `y` given the primary `p`. For a bare primary-censored distribution this is the delay density at the implied gap, `logpdf(get_dist(d), y - p)`; for an interval/truncation pipeline it is the interval-censored, truncated mass of the total `p + delay`.

See also: [`pdf`](/lib/internals#Distributions.pdf)

```julia
logpdf(
    d::CensoredDistributions._BatchedPrimaryConditional,
    ys::AbstractVector
) -> Any

```

Summed log density of a vector of observed delays under a batched [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional): each delay scored against its record's primary via the per-record conditional (secondary truncated below by the primary).

```julia
logpdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`cdf`](/lib/internals#Distributions.cdf)

```julia
logpdf(
    d::CensoredDistributions.CensoringIndicator,
    x::Real
) -> Any

```

Score a scalar observation as the censored (bounded) contribution, exactly as `dist` itself would score it. Used when no per-record indicator is supplied; see the joint-observation `logpdf` method for the per-record form.

See also: [`pdf`](/lib/internals#Distributions.pdf)

```julia
logpdf(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a joint observation `(value, censored)`: the log density of `dist` itself when `censored` is `true`, or the exact log density of `get_dist(dist)` otherwise.

`censored` is data carried alongside the observation, not a model parameter, so branching on it is safe under every AD backend the package supports - no differentiated quantity is inspected by the branch.

See also: [`CensoringIndicator`](/lib/public#CensoredDistributions.CensoringIndicator), [`indicate_censoring`](/lib/public#CensoredDistributions.indicate_censoring)

```julia
logpdf(d::Distribution{ArrayLikeVariate{N}}, x::AbstractArray{<:Real,N}) where {N}
```

Evaluate the logarithm of the probability density function of `d` at `x`.

This function checks if the size of `x` is compatible with distribution `d`. This check can be disabled by using `@inbounds`.

**Implementation**

Instead of `logpdf` one should implement `_logpdf(d, x)` which does not have to check the size of `x`.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`gradlogpdf`](@ref).

```julia
logpdf(d::Distribution{ArrayLikeVariate{N}}, x) where {N}
```

Evaluate the logarithm of the probability density function of `d` at every element in a collection `x`.

This function checks for every element of `x` if its size is compatible with distribution `d`. This check can be disabled by using `@inbounds`.

Here, `x` can be
- an array of dimension `> N` with `size(x)[1:N] == size(d)`, or

- an array of arrays `xi` of dimension `N` with `size(xi) == size(d)`.

```julia
logpdf(d::UnivariateDistribution, x::Real)
```

Evaluate the logarithm of probability density (mass) at `x`.

See also: [`pdf`](/lib/internals#Distributions.pdf).

```julia
logpdf(d::Union{UnivariateMixture, MultivariateMixture}, x)
```

Evaluate the logarithm of the (mixed) probability density function over `x`. Here, `x` can be a single sample or an array of multiple samples.

```julia
logpdf(d::ConvolvedDistributions.Convolved, x::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
logpdf(
    d::ConvolvedDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute log densities for a vector of points, analytically where [`convolved_logpdf`](@ref) has an exact route, otherwise as the log of the batched PDF solve.

Each numeric point is integrated over the same window the scalar path picks (shared composite panels plus per-point end corrections), so batched and scalar numeric log densities agree to well within ~1e-8 even for wide batches (typically near machine precision; extreme 100x-plus point spans stay within ~1e-6).

See also: [`logpdf`](/lib/internals#Distributions.logpdf), [`pdf`](/lib/internals#Distributions.pdf)

```julia
logpdf(d::ConvolvedDistributions.Difference, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
logpdf(d::ConvolvedDistributions.Product, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
logpdf(d::ConvolvedDistributions.Ratio, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
logpdf(d::ConvolvedDistributions.Compound, z::Real) -> Any

```

Compute the log probability density (or mass) function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

Statistics.mean

```julia
mean(d::CensoredDistributions.Latent) -> Any

```

Moments of a [`latent`](/lib/public#CensoredDistributions.latent) distribution as the length-2 vector over its `[primary, observed]` marginals, covering `mean`, `var`, `std` and `median`.

For bare primary-censored delays (no secondary interval or truncation), `mean` and `var` are closed-form sums over the independent primary and delay components. When interval-censored or truncated, numeric moments are estimated from a fixed-seed [`rand`](/lib/internals#Base.rand) sample of `d` (using exact primary moments unless truncation or arbitrary interval boundaries select on the primary). The observed `median` uses the numeric marginal quantile. `std` is the elementwise square root of `var`.

Conditional on a known primary, use [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional)`(d, p)`.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real}), [`marginal`](/lib/public#CensoredDistributions.marginal)

Statistics.mean

```julia
mean(d::ExponentiallyTilted) -> Any

```

Compute the mean of the distribution.

See also: [`var`](/lib/internals#Statistics.var-Tuple{ExponentiallyTilted}), [`std`](/lib/internals#Statistics.std-Tuple{ExponentiallyTilted})

Statistics.median

```julia
median(d::ExponentiallyTilted) -> Any

```

Compute the median of the distribution.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real}), [`mean`](/lib/internals#Statistics.mean-Tuple{CensoredDistributions.Latent})

Distributions.pdf

```julia
pdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the probability mass for the interval containing `x`.

See also: [`logpdf`](/lib/internals#Distributions.logpdf), [`cdf`](/lib/internals#Distributions.cdf)

```julia
pdf(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

Compute probability masses for an array of values using optimised vectorisation.

This method collects the unique interval boundaries, evaluates the CDF once at each and differences the cached values, as primarycensored's `dprimarycensored` does on a grid. For a uniform primary event the delay CDF is also shared between adjacent windows, following Jessica Cox's WrenOpt in JuliaBayes/Wren.jl.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::PrimaryConditional, y::Real) -> Any

```

Density of the observed time `y` given the primary `p`.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the probability density function.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(
    d::CensoredDistributions.CensoringIndicator,
    x::Real
) -> Any

```

Score a scalar observation as the censored (bounded) contribution, exactly as `dist` itself would score it. Used when no per-record indicator is supplied; see the joint-observation `pdf` method for the per-record form.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:value, :censored)}
) -> Any

```

Score a joint observation `(value, censored)`: the density of `dist` itself when `censored` is `true`, or the exact density of `get_dist(dist)` otherwise.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::Distribution{ArrayLikeVariate{N}}, x::AbstractArray{<:Real,N}) where {N}
```

Evaluate the probability density function of `d` at `x`.

This function checks if the size of `x` is compatible with distribution `d`. This check can be disabled by using `@inbounds`.

**Implementation**

Instead of `pdf` one should implement `_pdf(d, x)` which does not have to check the size of `x`. However, since the default definition of `pdf(d, x)` falls back to `logpdf(d, x)` usually it is sufficient to implement `logpdf`.

See also: [`logpdf`](/lib/internals#Distributions.logpdf).

```julia
pdf(d::Distribution{ArrayLikeVariate{N}}, x) where {N}
```

Evaluate the probability density function of `d` at every element in a collection `x`.

This function checks for every element of `x` if its size is compatible with distribution `d`. This check can be disabled by using `@inbounds`.

Here, `x` can be
- an array of dimension `> N` with `size(x)[1:N] == size(d)`, or

- an array of arrays `xi` of dimension `N` with `size(xi) == size(d)`.

```julia
pdf(d::UnivariateDistribution, x::Real)
```

Evaluate the probability density (mass) at `x`.

See also: [`logpdf`](/lib/internals#Distributions.logpdf).

```julia
pdf(d::Union{UnivariateMixture, MultivariateMixture}, x)
```

Evaluate the (mixed) probability density function over `x`. Here, `x` can be a single sample or an array of multiple samples.

```julia
pdf(d::ConvolvedDistributions.Convolved, x::Real) -> Any

```

Compute the probability density function.

Routes through [`convolved_pdf`](@ref) analytical fast path where one applies, otherwise the AD-safe numeric density convolution $f_X(x) = \int f_R(x - t) f_C(t) \, dt$. Any number of components is handled uniformly.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(
    d::ConvolvedDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute densities for a vector of points (see the batched [`cdf`](/lib/internals#Distributions.cdf) method for the analytic-vs-numeric routing).

See also: [`pdf`](/lib/internals#Distributions.pdf)

```julia
pdf(d::ConvolvedDistributions.Difference, z::Real) -> Any

```

Compute the probability density function.

Uses the exact analytic `Normal`-`Normal` density where it applies, otherwise the AD-safe numeric cross-correlation $f_Z(z) = \int f_X(z + y) f_Y(y)\,\mathrm{d}y$.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::ConvolvedDistributions.Product, z::Real) -> Any

```

Compute the probability density function.

Uses the exact analytic `LogNormal`-`LogNormal` density where it applies, otherwise the AD-safe numeric Mellin convolution $f_Z(z) = \int f_X(z / y) f_Y(y) \frac{\mathrm{d}y}{y}$.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::ConvolvedDistributions.Ratio, z::Real) -> Any

```

Compute the probability density function.

Uses the exact analytic ratio density where one applies, otherwise the AD-safe numeric quadrature $f_Z(z) = \int |y| f_X(z y) f_Y(y) \,\mathrm{d}y$.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::ConvolvedDistributions.Compound, z::Real) -> Any

```

Compute the probability density (or mass) function.

Uses the analytic thinning closed form where one applies, otherwise the exact lattice recursion (`Discrete`-typed, a probability mass) or the exact mixture $f_Z(z) = \sum_n \mathbb{P}(N = n) f_X^{*n}(z)$ of `n`-fold closed forms (`Continuous`-typed, a density for `z > 0`). By convention `pdf(d, 0)` of a `Continuous`-typed compound is the point mass $\mathbb{P}(N = 0)$; see the `Compound` docstring's _The atom at zero_ section.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

Statistics.quantile

```julia
quantile(
    d::CensoredDistributions.IntervalCensored,
    p::Real
) -> Any

```

Compute the quantile by inverting the step CDF.

The continuous quantile of the underlying distribution is mapped onto the interval structure in the same way as `rand`, so quantiles and random draws agree in distribution:
- For regular intervals: the start of the interval containing the continuous quantile, a multiple of the interval width.

- For arbitrary intervals: the lower boundary of the interval containing it.

`p = 0` and `p = 1` return `minimum(d)` and `maximum(d)`.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Statistics.quantile

```julia
quantile(d::PrimaryConditional, q::Real) -> Any

```

Quantile (inverse CDF) of the observed time given the primary `p` (bare secondary only; the interval/truncation pipeline has no closed-form quantile).

See also: [`cdf`](/lib/internals#Distributions.cdf)

Statistics.quantile

```julia
quantile(d::ExponentiallyTilted, p::Real) -> Any

```

Compute the quantile function (inverse CDF) using analytical formula.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Base.rand

```julia
rand(
    rng::Random.AbstractRNG,
    d::CensoredDistributions.IntervalCensored
) -> Any

```

Generate a random sample by discretising a sample from the underlying distribution.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
rand(
    rng::Random.AbstractRNG,
    d::CensoredDistributions.Latent
) -> NamedTuple{(:primary, :observed), <:Tuple{Any, Any}}

```

Draw a labelled latent event record `(primary = ..., observed = ...)`: a primary event time from the primary prior, then the observed time from [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional) given that primary. The draw is a `NamedTuple` (self-labelling; the underlying scored representation is the vector `[primary, observed]`).

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
rand(rng::Random.AbstractRNG, d::PrimaryConditional) -> Any

```

Draw an observed time given the primary `p`. For a bare primary-censored distribution this is `p + rand(get_dist(d))`; for a pipeline the total is truncated to the bounds and floored to its interval.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
rand(
    rng::Random.AbstractRNG,
    d::CensoredDistributions._BatchedPrimaryConditional
) -> Any

```

Draw one observed delay per record from its primary-conditional secondary.

```julia
rand(rng::Random.AbstractRNG, d::ExponentiallyTilted) -> Any

```

Generate a random sample using inverse transform sampling.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real})

```julia
rand([rng::AbstractRNG,] s::Sampleable)
```

Generate one sample for `s`.

```julia
rand([rng::AbstractRNG,] s::Sampleable, n::Int)
```

Generate `n` samples from `s`. The form of the returned object depends on the variate form of `s`:
- When `s` is univariate, it returns a vector of length `n`.

- When `s` is multivariate, it returns a matrix with `n` columns.

- When `s` is matrix-variate, it returns an array, where each element is a sample matrix.
    rand([rng::AbstractRNG,] s::Sampleable, dim1::Int, dim2::Int...)   rand([rng::AbstractRNG,] s::Sampleable, dims::Dims)

Generate an array of samples from `s` whose shape is determined by the given dimensions.

```julia
rand(rng::AbstractRNG, d::UnivariateDistribution)
```

Generate a scalar sample from `d`. The general fallback is `quantile(d, rand())`.

```julia
rand(::AbstractRNG, ::Distributions.AbstractMvNormal)
```

Sample a random vector from the provided multi-variate normal distribution.

```julia
rand(::AbstractRNG, ::Sampleable)
```

Samples from the sampler and returns the result.

```julia
rand(d::Union{UnivariateMixture, MultivariateMixture})
```

Draw a sample from the mixture model `d`.

```julia
rand(d::Union{UnivariateMixture, MultivariateMixture}, n)
```

Draw `n` samples from `d`.

Statistics.std

```julia
std(d::ExponentiallyTilted) -> Any

```

Compute the standard deviation of the distribution.

See also: [`mean`](/lib/internals#Statistics.mean-Tuple{CensoredDistributions.Latent}), [`var`](/lib/internals#Statistics.var-Tuple{ExponentiallyTilted})

>
> Missing docstring for `CensoredDistributions.support`. Check Documenter's build log for details.
>

Statistics.var

```julia
var(d::ExponentiallyTilted) -> Any

```

Compute the variance of the distribution.

See also: [`mean`](/lib/internals#Statistics.mean-Tuple{CensoredDistributions.Latent}), [`std`](/lib/internals#Statistics.std-Tuple{ExponentiallyTilted})
