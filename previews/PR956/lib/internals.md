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
- [`Base.rand`](#Base.rand-Tuple{Random.AbstractRNG,%20CensoredDistributions.Latent})
- [`CensoredDistributions._batched_cdf`](#CensoredDistributions._batched_cdf)
- [`CensoredDistributions._cdf_at_ends`](#CensoredDistributions._cdf_at_ends)
- [`CensoredDistributions._check_dist`](#CensoredDistributions._check_dist)
- [`CensoredDistributions._dist_eltype`](#CensoredDistributions._dist_eltype)
- [`CensoredDistributions._each_share`](#CensoredDistributions._each_share)
- [`CensoredDistributions._insupport`](#CensoredDistributions._insupport)
- [`CensoredDistributions._params`](#CensoredDistributions._params)
- [`CensoredDistributions._partype`](#CensoredDistributions._partype)
- [`CensoredDistributions._quantile`](#CensoredDistributions._quantile)
- [`Distributions.cdf`](#Distributions.cdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})
- [`Distributions.logpdf`](#Distributions.logpdf-Tuple{CensoredDistributions.Latent,%20AbstractVector})
- [`Distributions.pdf`](#Distributions.pdf-Tuple{CensoredDistributions.IntervalCensored,%20AbstractVector{<:Real}})
- [`Distributions.support`](#Distributions.support)
- [`Statistics.mean`](#Statistics.mean-Tuple{CensoredDistributions.IntervalCensored})
- [`Statistics.mean`](#Statistics.mean-Tuple{CensoredDistributions.Latent})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real})
- [`StatsAPI.loglikelihood`](#StatsAPI.loglikelihood-Tuple{CensoredDistributions.CensoringIndicator,%20NamedTuple{(:values,%20:censored)}})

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
struct _SecondaryConditional{D, B, I, P<:Real, Z} <: Distributions.Distribution{Distributions.Univariate, Distributions.Continuous}
```

The distribution of the observed time under a `double_interval_censored` pipeline given a realised primary `p`: the continuous total `p + delay` truncated to `[lower, upper]` and interval-censored on the absolute grid. Scored with `logpdf`/`rand` (no closed-form `cdf`/`quantile`) and scaled by the pipeline truncation constant so the joint over `p` integrates to the analytic `double_interval_censored` marginal. A `nothing` `interval` is the truncated-only continuous case.

Fields `delay`, `lower`, `upper`, `interval`, `p`, `logZ`. Always carries a truncation or an interval; the bare untruncated case is a `_ShiftedDelayCore` instead.

---

**Fields**
- `delay::Any`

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

CensoredDistributions._batched_cdf

```julia
_batched_cdf(dist, xs::AbstractVector) -> Any

```

```julia
_batched_cdf(dist, xs)
```

The CDF of `dist` at each of the sorted, non-empty interior boundaries `xs`. A primary-censored law is evaluated in one batched call, which can share work between the points.

CensoredDistributions._cdf_at_ends

```julia
_cdf_at_ends(
    d::CensoredDistributions.IntervalCensored,
    ends::AbstractVector
) -> NamedTuple{(:values, :places, :before, :bottom, :top), <:Tuple{Any, Any, Int64, Any, Any}}

```

```julia
_cdf_at_ends(d::IntervalCensored, ends)
```

The CDF of `_mass_law(get_dist(d))` at each of `ends`, to be read with `_cdf_at(cdfs, i)`.

The CDF is evaluated once for each distinct end inside the support, as primarycensored's `dprimarycensored` evaluates it once on a grid (https://primarycensored.epinowcast.org/reference/dprimarycensored.html). They go in one call to `_batched_cdf`, which for a uniform primary event shares the delay CDF between adjacent windows, following Jessica Cox's WrenOpt in JuliaBayes/Wren.jl.

An end at or past an edge of the support has the value of the edge. It is not evaluated, as its gradient can be `NaN`. The values are read where they are rather than copied out for each end, as Enzyme differentiates every copy.

CensoredDistributions._check_dist

```julia
_check_dist(d) -> Any
_check_dist(d, name::AbstractString) -> Any

```

```julia
_check_dist(d, name::AbstractString = "dist")
```

Validate that `d` is a distribution-like object rather than a scalar `Number` or `AbstractArray`, which would otherwise pass duck-typed bounds via `Base` or `Statistics` fallbacks.

CensoredDistributions._dist_eltype

```julia
_dist_eltype(_::Type{D}) -> Any

```

```julia
_dist_eltype(::Type{D}) where {D}
```

Return `eltype(D)` when defined specifically, mapping `Any` (default for minimal duck types) to `Float64`.

CensoredDistributions._each_share

```julia
_each_share(
    share,
    outside,
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

```julia
_each_share(share, outside, d, x)
```

The mass of the interval containing each `x` as `share` of the mass kept, which is `_share_from_cdfs` or `_log_share_from_cdfs`, and `outside` where there is no such interval. The CDF is evaluated once per unique interval end.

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

CensoredDistributions._quantile

```julia
_quantile(
    d::Distributions.UnivariateDistribution,
    p::Real
) -> Any

```

```julia
_quantile(d, p::Real)
```

Return `quantile(d, p)`, or invert the `cdf` of a duck-typed distribution.

Distributions.cdf

```julia
cdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the cumulative distribution function, `P(Y <= x)`.

Each interval's mass sits on its start, so the CDF at `x` is the underlying CDF at the end of the interval containing `x`. It agrees with the sum of [`pdf`](/lib/internals#Distributions.pdf-Tuple{CensoredDistributions.IntervalCensored,%20AbstractVector{<:Real}}) over the interval starts up to `x`.

StatsAPI.loglikelihood

```julia
loglikelihood(
    d::CensoredDistributions.CensoringIndicator,
    obs::NamedTuple{(:values, :censored)}
) -> Any

```

Score a table of joint observations `(values, censored)`, one record per index: the sum of each record's log density.

Distributions.logpdf

```julia
logpdf(
    d::CensoredDistributions.Latent,
    x::AbstractVector
) -> Any

```

Joint log density of a [`latent`](/lib/public#CensoredDistributions.latent) record `x = [primary, observed]`: the primary prior density plus the [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional) of the observed time given the primary, `logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)`. The labelled `NamedTuple` `(primary = ..., observed = ...)` is also accepted.

To score observed times against known primaries, use [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional)`(d, p)` (one record) or `PrimaryConditional(d, ps)` (many records sharing `d`).

See also: [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional), [`rand`](/lib/internals#Base.rand-Tuple{Random.AbstractRNG,%20CensoredDistributions.Latent})

Statistics.mean

```julia
mean(d::CensoredDistributions.IntervalCensored) -> Any

```

The mean of the values recorded, which are the starts of the intervals.

It is a sum over the intervals. A law with no upper or lower end is summed until what is left is about 1e-7 of the result, judged from how fast the last parts fall. A law that needs more than 262,144 intervals for that, such as one with an infinite mean, gives an error. The variance, skewness and excess kurtosis are summed in the same way.

Statistics.mean

```julia
mean(d::CensoredDistributions.Latent) -> Any

```

Moments of a [`latent`](/lib/public#CensoredDistributions.latent) distribution as the length-2 vector over its `[primary, observed]` marginals, covering `mean`, `var`, `std` and `median`.

Bare primary-censored delays have closed forms, and the moments of an interval-censored observed time are sums over its intervals. A truncation favours some primary event times over others, so their moments, and those of a truncated observed time with no intervals, are found by quadrature. The `median` of the primary event under a truncation comes from a fixed-seed [`rand`](/lib/internals#Base.rand-Tuple{Random.AbstractRNG,%20CensoredDistributions.Latent}) sample of `d` and has no gradient. The observed `median` uses the numeric marginal quantile. `std` is the elementwise square root of `var`.

Conditional on a known primary, use [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional)`(d, p)`.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real}), [`marginal`](/lib/public#CensoredDistributions.marginal)

Distributions.pdf

```julia
pdf(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

The probability of the interval holding each value of `x`.

One call for many values is faster than a call for each, as `logpdf` and `cdf` are too, because each distinct interval end is evaluated once.

A probability far in a tail is right to about 1e-12 rather than to a number of digits. `logpdf` keeps its digits there, so use it for a likelihood.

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

See also: [`cdf`](/lib/internals#Distributions.cdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})

Base.rand

```julia
rand(
    rng::Random.AbstractRNG,
    d::CensoredDistributions.Latent
) -> NamedTuple{(:primary, :observed), <:Tuple{Any, Any}}

```

Draw a labelled latent event record `(primary = ..., observed = ...)`: a primary event time from the primary prior, then the observed time from [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional) given that primary. The draw is a `NamedTuple` (self-labelling; the underlying scored representation is the vector `[primary, observed]`).

See also: [`logpdf`](/lib/internals#Distributions.logpdf-Tuple{CensoredDistributions.Latent,%20AbstractVector})

Distributions.support

```julia
support(
    d::CensoredDistributions.IntervalCensored{D, <:AbstractVector}
) -> Any

```

The values that an interval-censored law can record: the starts of its intervals.

With boundaries these are the boundaries that the law reaches, where the mass at or above the last one sits on it. With a width they are its multiples, and a law with no upper or lower end gives an error, as its values cannot be listed.

An interval that starts where the law ends holds none of a continuous law. A law truncated at `upper = 10` and recorded in whole days ends at 9.

**Examples**

```julia
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Gamma(4, 10), [0, 18, 65, 100]);

julia> support(d)
4-element Vector{Int64}:
   0
  18
  65
 100

julia> fortnights = interval_censored(truncated(Gamma(4, 10); upper = 60), 14);

julia> support(fortnights)
0:14:56
```

```julia
support(d::DiscreteNonParametric)
```

Get a sorted AbstractVector defining the support of `d`.
