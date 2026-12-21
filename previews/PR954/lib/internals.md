# Internal Documentation

Documentation for `CensoredDistributions`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`Base.rand`](#Base.rand)
- [`CensoredDistributions._cdf_ad_safe`](#CensoredDistributions._cdf_ad_safe)
- [`CensoredDistributions._check_dist`](#CensoredDistributions._check_dist)
- [`CensoredDistributions._collect_unique_boundaries`](#CensoredDistributions._collect_unique_boundaries)
- [`CensoredDistributions._compute_boundary_cdfs`](#CensoredDistributions._compute_boundary_cdfs)
- [`CensoredDistributions._compute_pdfs_with_cache`](#CensoredDistributions._compute_pdfs_with_cache)
- [`CensoredDistributions._dist_eltype`](#CensoredDistributions._dist_eltype)
- [`CensoredDistributions._initial_mean`](#CensoredDistributions._initial_mean)
- [`CensoredDistributions._initial_quantile`](#CensoredDistributions._initial_quantile)
- [`CensoredDistributions._insupport`](#CensoredDistributions._insupport)
- [`CensoredDistributions._logcdf_ad_safe`](#CensoredDistributions._logcdf_ad_safe)
- [`CensoredDistributions._lookup_boundary_cdf`](#CensoredDistributions._lookup_boundary_cdf)
- [`CensoredDistributions._make_weibull_g`](#CensoredDistributions._make_weibull_g)
- [`CensoredDistributions._params`](#CensoredDistributions._params)
- [`CensoredDistributions._partype`](#CensoredDistributions._partype)
- [`CensoredDistributions._quantile_optimization`](#CensoredDistributions._quantile_optimization)
- [`Distributions.cdf`](#Distributions.cdf)
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{CensoredDistributions.Convolved,%20Real})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{CensoredDistributions.IntervalCensored,%20Real})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{ExponentiallyTilted,%20Real})
- [`Distributions.logcdf`](#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})
- [`Distributions.logpdf`](#Distributions.logpdf)
- [`Distributions.pdf`](#Distributions.pdf)
- [`Statistics.mean`](#Statistics.mean-Tuple{ExponentiallyTilted})
- [`Statistics.median`](#Statistics.median-Tuple{ExponentiallyTilted})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{ExponentiallyTilted,%20Real})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{CensoredDistributions.IntervalCensored,%20Real})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{CensoredDistributions.PrimaryCensored,%20Real})
- [`Statistics.std`](#Statistics.std-Tuple{ExponentiallyTilted})
- [`Statistics.var`](#Statistics.var-Tuple{ExponentiallyTilted})

## Internal API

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

Returns a sorted vector of unique boundaries with appropriate type promotion. The boundaries are functions of the (constant) lags and the interval spec, not the distribution's AD parameters, so AD rules mark this non-differentiable (the `unique`/sort internals are never traced); see the AD extensions (#699, #701).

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

Evaluate the boundary CDF once per unique boundary, returning a vector parallel to the sorted unique `boundaries`. `cdf_ad_safe` keeps the `Gamma` path differentiable (see #257). CDF values keep their natural type so the AD tangent is not stripped. Boundaries at or below `minimum(dist)` / at or above `maximum(dist)` get the literal `0` / `1` (typed via `partype`) instead of an evaluation, mirroring the scalar [`pdf`](/lib/internals#Distributions.pdf) guard; evaluating `cdf_ad_safe` at a degenerate boundary (e.g. `LogNormal` at `0`) would poison the reverse sweep with a `-Inf`/`NaN` adjoint (#699).

CensoredDistributions._compute_pdfs_with_cache

```julia
_compute_pdfs_with_cache(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real},
    boundaries::AbstractVector,
    cdf_values::AbstractVector
) -> Any

```

```julia
_compute_pdfs_with_cache(d, x, boundaries, cdf_values)
```

Compute PDFs efficiently using the cached boundary CDFs held in the parallel arrays `boundaries` (sorted, unique) and `cdf_values`.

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

Look up the cached CDF for boundary `b` in the sorted, unique `boundaries` vector via `searchsortedfirst`, returning the matching `cdf_values` entry. The concretely-typed parallel arrays plus an index lookup keep the boundary CDF cache type-stable so the AD tangent is tracked through it (#699).

CensoredDistributions._make_weibull_g

```julia
_make_weibull_g(
    k::Real,
    λ::Real
) -> CensoredDistributions.var"#weibull_g_specialized#_make_weibull_g##0"{<:Real, <:Real}

```

Function factory for optimized Weibull g function.

Creates a specialized function with pre-computed constants for g(t; k, λ) = γ(1 + 1/k, (t/λ)^k) where γ is the lower incomplete gamma function.

Pre-computes `inv_k = 1/k` and `a = 1 + inv_k` to avoid repeated computation in the returned specialized function.

**Arguments**
- `k::Real`: Weibull shape parameter

- `λ::Real`: Weibull scale parameter

**Returns**

A specialized function `weibull_g_specialized(t::Real)` that efficiently computes the Weibull g function using pre-computed constants.

**Examples**

```julia
weibull_g_func = _make_weibull_g(2.0, 1.5)
g_val = weibull_g_func(3.0)
```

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

CensoredDistributions._quantile_optimization

```julia
_quantile_optimization(
    d,
    p::Real;
    initial_guess_fn,
    result_postprocess_fn,
    check_nan
) -> Any

```

Internal function for quantile optimization using numerical methods.

Solves the equation `cdf(d, q) - p = 0` using the Nelder-Mead algorithm. This is shared logic used by both `PrimaryCensored` and `IntervalCensored` quantile functions.

**Arguments**
- `d`: The distribution for which to compute the quantile

- `p`: The probability value in `[0, 1]`

**Keyword Arguments**
- `initial_guess_fn`: Function that takes `(d, p)` and returns initial guess vector. If `nothing`, uses `quantile(get_dist(d), p)` as scalar initial guess.

- `result_postprocess_fn`: Function to post-process the optimization result. Defaults to identity (no post-processing).

- `check_nan`: If `true`, explicitly check for NaN input values.

**Returns**

The quantile value after optimization and post-processing.

**Implementation Details**
- Validates that p ∈ `[0, 1]` (with optional NaN checking)

- Handles boundary cases p=0 (minimum) and p=1 (maximum) analytically

- Creates objective function `(cdf(d, q) - p)^2` with support checking

- Uses heavy penalty for values outside distribution support

- Solves with Nelder-Mead algorithm with tight tolerances

- Checks convergence and applies post-processing to result

**Type Stability**

This function is designed to maintain type stability when the initial guess function and post-processing function are type-stable.

Distributions.cdf

```julia
cdf(
    d::CensoredDistributions.PrimaryCensored,
    x::Real
) -> Any

```

Compute the cumulative distribution function.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
cdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the cumulative distribution function.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
cdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the cumulative distribution function.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real}), [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
cdf(d::CensoredDistributions.Convolved, x::Real) -> Any

```

Compute the cumulative distribution function.

Uses an analytical convolution when `Distributions.convolve` applies to all component pairs, otherwise AD-safe numeric quadrature.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
cdf(
    d::CensoredDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute the CDF for a vector of evaluation points using a single quadrature solve (the integrand returns a vector).

See also: [`cdf`](/lib/internals#Distributions.cdf)

```julia
cdf(d::UnivariateDistribution, x::Real)
```

Evaluate the cumulative probability at `x`.

See also [`ccdf`](@ref), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real}), and [`logccdf`](@ref).

```julia
cdf(d::ConvolvedDistributions.Convolved, x::Real) -> Any

```

Compute the cumulative distribution function.

Routes through [`convolved_cdf`](@ref) (S1, review A): an analytical fast path where a component pair collapses (`d1 + d2` names a distribution) or a component-specific method exists, otherwise AD-safe numeric quadrature. Any number of components is handled uniformly – there is no separate two-component-only path.

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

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

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
cdf(d::ConvolvedDistributions.Product, z::Real) -> Any

```

Compute the cumulative distribution function.

Uses the analytic `LogNormal`-`LogNormal` product where it applies, otherwise AD-safe numeric quadrature of $\int F_X(z / y) f_Y(y)\,\mathrm{d}y$ in its survival form $F_Y(u) - \int \bar{F}_X(z / y) f_Y(y)\,\mathrm{d}y$, which stays accurate when `Y`'s density diverges at zero (shape below one).

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
cdf(d::ConvolvedDistributions.Ratio, z::Real) -> Any

```

Compute the cumulative distribution function.

Uses the analytic ratio where one applies, otherwise AD-safe numeric quadrature split into the `Y > 0` / `Y < 0` branches (see the `Ratio` docstring's _Density and CDF computation_ section).

See also: [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

Distributions.logcdf

```julia
logcdf(
    d::CensoredDistributions.PrimaryCensored,
    x::Real
) -> Any

```

Compute the log cumulative distribution function.

See also: [`cdf`](/lib/internals#Distributions.cdf)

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
logcdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the log cumulative distribution function.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.logcdf

```julia
logcdf(d::CensoredDistributions.Convolved, x::Real) -> Any

```

Compute the log cumulative distribution function.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Distributions.logpdf

```julia
logpdf(
    d::CensoredDistributions.PrimaryCensored,
    x::Real
) -> Any

```

Compute the log probability density function using numerical differentiation of the log CDF.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
logpdf(
    d::CensoredDistributions.IntervalCensored,
    x::Real
) -> Any

```

Compute the log probability mass for the interval containing `x`.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
logpdf(
    d::CensoredDistributions.IntervalCensored,
    x::AbstractVector{<:Real}
) -> Any

```

Compute log probability masses for an array of values using optimised PDF computation.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
logpdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`cdf`](/lib/internals#Distributions.cdf)

```julia
logpdf(d::CensoredDistributions.Convolved, x::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
logpdf(
    d::CensoredDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute log densities for a vector of points, reusing the batched PDF solve for the numeric path.

See also: [`logpdf`](/lib/internals#Distributions.logpdf), [`pdf`](/lib/internals#Distributions.pdf)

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

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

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

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
logpdf(d::ConvolvedDistributions.Product, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
logpdf(d::ConvolvedDistributions.Ratio, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logcdf`](/lib/internals#Distributions.logcdf-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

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

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.PrimaryCensored,%20Real}), [`mean`](/lib/internals#Statistics.mean-Tuple{ExponentiallyTilted})

Distributions.pdf

```julia
pdf(
    d::CensoredDistributions.PrimaryCensored,
    x::Real
) -> Any

```

Compute the probability density function using numerical differentiation.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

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

This method collects unique interval boundaries, computes CDFs once, then uses cached values for efficient PDF computation across the array.

See also: [`pdf`](/lib/internals#Distributions.pdf), [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::ExponentiallyTilted, x::Real) -> Any

```

Compute the probability density function.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(d::CensoredDistributions.Convolved, x::Real) -> Any

```

Compute the probability density function.

Uses the exact analytical convolved density where `Distributions.convolve` applies to all component pairs, otherwise the AD-safe numeric density convolution $f_X(x) = \int f_R(x - t) f_C(t) \, dt$.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
pdf(
    d::CensoredDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute densities for a vector of points using a single quadrature solve (the integrand returns a vector).

See also: [`pdf`](/lib/internals#Distributions.pdf)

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

Routes through [`convolved_pdf`](@ref) (S1, review A): an analytical fast path where one applies, otherwise the AD-safe numeric density convolution $f_X(x) = \int f_R(x - t) f_C(t) \, dt$. Any number of components is handled uniformly.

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

Statistics.quantile

```julia
quantile(
    d::CensoredDistributions.PrimaryCensored,
    p::Real
) -> Any

```

Compute the quantile (inverse CDF) using numerical optimization.

See also: [`cdf`](/lib/internals#Distributions.cdf)

Statistics.quantile

```julia
quantile(
    d::CensoredDistributions.IntervalCensored,
    p::Real
) -> Any

```

Compute the quantile using numerical optimization.

The returned quantile respects the interval structure:
- For regular intervals: quantiles are multiples of the interval width

- For arbitrary intervals: quantiles correspond to interval boundary values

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
    d::CensoredDistributions.PrimaryCensored
) -> Any

```

Generate a random sample by summing samples from delay and primary event distributions.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
rand(
    rng::Random.AbstractRNG,
    d::CensoredDistributions.IntervalCensored
) -> Any

```

Generate a random sample by discretising a sample from the underlying distribution.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

```julia
rand(rng::Random.AbstractRNG, d::ExponentiallyTilted) -> Any

```

Generate a random sample using inverse transform sampling.

See also: [`quantile`](/lib/internals#Statistics.quantile-Tuple{CensoredDistributions.PrimaryCensored,%20Real})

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

See also: [`mean`](/lib/internals#Statistics.mean-Tuple{ExponentiallyTilted}), [`var`](/lib/internals#Statistics.var-Tuple{ExponentiallyTilted})

Statistics.var

```julia
var(d::ExponentiallyTilted) -> Any

```

Compute the variance of the distribution.

See also: [`mean`](/lib/internals#Statistics.mean-Tuple{ExponentiallyTilted}), [`std`](/lib/internals#Statistics.std-Tuple{ExponentiallyTilted})
