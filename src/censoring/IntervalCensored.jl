@doc "

Interval-censored distribution where continuous values are observed only within
intervals.

Supports both:
- Regular intervals: fixed-width intervals (e.g., daily reporting)
- Arbitrary intervals: custom interval boundaries

"
struct IntervalCensored{D, T} <:
    UnivariateDistribution{ValueSupport}
    "The underlying continuous distribution"
    dist::D
    "Either a scalar (regular intervals) or vector (boundaries for arbitrary intervals)"
    boundaries::T

    function IntervalCensored(dist::D, interval::Real) where {D}
        _check_dist(dist, "dist")
        interval > 0 || throw(ArgumentError("Interval width must be positive"))
        return new{D, typeof(interval)}(dist, interval)
    end

    function IntervalCensored(dist::D, boundaries::AbstractVector{<:Real}) where {D}
        _check_dist(dist, "dist")
        length(boundaries) >= 2 ||
            throw(ArgumentError("Must provide at least 2 interval boundaries"))
        issorted(boundaries) ||
            throw(ArgumentError("Interval boundaries must be sorted"))
        all(diff(boundaries) .> 0) ||
            throw(
            ArgumentError("Interval boundaries must be strictly increasing")
        )

        return new{D, typeof(boundaries)}(dist, boundaries)
    end
end

@doc "

Construct an interval-censored distribution with regular intervals.

Creates a distribution where observations are censored to regular intervals of
width `interval`, starting from 0. For example, with `interval=1`, observations
fall into [0,1), [1,2), [2,3), etc.

# Arguments
- `dist`: The underlying continuous distribution
- `interval`: Width of regular intervals (must be positive)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 1.0);  # daily reporting intervals

julia> round(pdf(d, 5.0); digits = 4)  # mass of the interval containing 5
0.1915

julia> quantile(d, 0.25)  # 25th percentile, an interval boundary
4.0
```
"
function interval_censored(dist, interval::Real)
    return IntervalCensored(dist, interval)
end

@doc "

Construct an interval-censored distribution with arbitrary intervals.

Creates a distribution where observations are censored to specified intervals
defined by the boundaries. For example, with `boundaries=[0, 2, 5, 10]`,
observations fall into [0,2), [2,5), or [5,10).

# Arguments
- `dist`: The underlying continuous distribution
- `boundaries`: Vector of interval boundaries (must be sorted and strictly increasing, minimum length 2)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> age_dist = interval_censored(Normal(40, 20), [0, 18, 65, 100]);  # age groups

julia> quantile(age_dist, 0.75)  # 75th percentile, a boundary value
65
```
"
function interval_censored(
        dist, boundaries::AbstractVector{<:Real}
    )
    return IntervalCensored(dist, boundaries)
end

@doc raw"""

Whether `d` censors to regular intervals of a fixed width.

Returns `true` when `d` was built from a single interval width and `false` when
it was built from a vector of boundaries.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 1.0);

julia> CensoredDistributions.is_regular_intervals(d)
true
```
"""
is_regular_intervals(d::IntervalCensored{D, <:Real}) where {D} = true
is_regular_intervals(d::IntervalCensored{D, <:AbstractVector}) where {D} = false

@doc raw"""

The width of the regular intervals `d` censors to.

Only defined when [`is_regular_intervals`](@ref) is `true`.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 0.5);

julia> CensoredDistributions.interval_width(d)
0.5
```
"""
interval_width(d::IntervalCensored{D, <:Real}) where {D} = d.boundaries

@doc raw"""

The interval boundaries of `d`.

Returns the interval width for regular intervals and the boundary vector for
arbitrary intervals, exactly as passed to [`interval_censored`](@ref).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(40, 20), [0, 18, 65, 100]);

julia> CensoredDistributions.boundaries(d)
4-element Vector{Int64}:
   0
  18
  65
 100
```
"""
boundaries(d::IntervalCensored) = d.boundaries

# Floor value to interval
function floor_to_interval(x::Real, interval::Real)
    return floor(x / interval) * interval
end

# Find which interval contains x for arbitrary intervals
function find_interval_index(x::Real, intervals::AbstractVector)
    if x < intervals[1]
        return 0  # Before first interval
    elseif x >= intervals[end]
        return length(intervals)  # After last interval
    else
        # Binary search for efficiency
        return searchsortedlast(intervals, x)
    end
end

# Find the appropriate boundary for quantile purposes (left boundary of
# containing interval)
function find_interval_boundary(x::Real, intervals::AbstractVector)
    idx = find_interval_index(x, intervals)
    if idx == 0
        return intervals[1]  # First boundary
    elseif idx >= length(intervals)
        return intervals[end]  # Last boundary
    else
        return intervals[idx]  # Left boundary of containing interval
    end
end

# Shared interval-bounds helpers for both `IntervalCensored` and `_SecondaryConditional`.
function _interval_bounds(width::Real, x::Real)
    lower = floor_to_interval(x, width)
    return (lower, lower + width)
end
function _interval_bounds(boundaries::AbstractVector, x::Real)
    idx = find_interval_index(x, boundaries)
    if idx == 0 || idx == length(boundaries)
        T = float(promote_type(typeof(x), eltype(boundaries)))
        return (T(NaN), T(NaN))
    end
    return (boundaries[idx], boundaries[idx + 1])
end

# Get interval bounds for a value
function get_interval_bounds(d::IntervalCensored, x::Real)
    return _interval_bounds(d.boundaries, x)
end

# Distribution interface methods
function params(d::IntervalCensored)
    if is_regular_intervals(d)
        return (_params(get_dist(d))..., d.boundaries)
    else
        return (_params(get_dist(d))..., d.boundaries)
    end
end

Base.eltype(::Type{<:IntervalCensored{D, T}}) where {D, T} = _dist_eltype(D)
function Distributions.partype(d::IntervalCensored)
    return promote_type(_partype(get_dist(d)), _numeric_partype(eltype(d.boundaries)))
end

function minimum(d::IntervalCensored)
    cont_min = minimum(get_dist(d))
    if is_regular_intervals(d)
        return floor_to_interval(cont_min, interval_width(d))
    else
        # Find first interval that could contain values
        idx = find_interval_index(cont_min, d.boundaries)
        return idx > 0 ? d.boundaries[idx] : d.boundaries[1]
    end
end

function maximum(d::IntervalCensored)
    cont_max = maximum(get_dist(d))
    if is_regular_intervals(d)
        return floor_to_interval(cont_max, interval_width(d))
    else
        # Find last interval that could contain values
        idx = find_interval_index(cont_max, d.boundaries)
        return idx < length(d.boundaries) ? d.boundaries[idx] :
            d.boundaries[end - 1]
    end
end

function insupport(d::IntervalCensored, x::Real)
    # For interval-censored distributions, support is continuous within the
    # underlying distribution. The PDF is non-zero for any x where the underlying
    # distribution has support
    return _insupport(get_dist(d), x)
end

#### Probability functions

@doc "

Compute the probability mass for the interval containing `x`.

See also: [`logpdf`](@ref), [`cdf`](@ref)
"
function pdf(d::IntervalCensored, x::Real)
    lower, upper = get_interval_bounds(d, x)
    if isnan(lower) || isnan(upper)
        return 0.0
    end

    # Handle boundary cases for distributions with bounded support
    dist_min = minimum(get_dist(d))
    dist_max = maximum(get_dist(d))

    # For lower bound at or below distribution minimum, CDF is 0.
    # `cdf_ad_safe` routes `Gamma` through `_gamma_cdf` so the boundary
    # CDF stays differentiable; stock `cdf(Gamma, x)` hits `gamma_inc`,
    # which no AD backend can push `Dual`/tracked numbers through (#257).
    z = zero(_partype(get_dist(d)))
    cdf_lower = lower <= dist_min ? z : _cdf_ad_safe(get_dist(d), lower)

    # For upper bound at or above distribution maximum, CDF is 1
    cdf_upper = upper >= dist_max ? z + one(z) : _cdf_ad_safe(get_dist(d), upper)

    return max(cdf_upper - cdf_lower, zero(cdf_upper))
end

@doc "

Compute the log probability mass for the interval containing `x`.

See also: [`pdf`](@ref), [`logcdf`](@ref)
"
function logpdf(d::IntervalCensored, x::Real)
    if !insupport(d, x)
        return -Inf
    end
    return log(pdf(d, x))
end

#### Vectorised PDF optimization

"""
    _collect_unique_boundaries(d::IntervalCensored, x::AbstractVector)

Collect all unique interval boundaries needed for vectorised PDF computation.

Returns a sorted vector of unique boundaries with appropriate type promotion.
The boundaries are functions of the (constant) lags and the interval spec, not
the distribution's AD parameters, so AD rules mark this non-differentiable (the
`unique`/sort internals are never traced); see the AD extensions (#699, #701).
"""
function _collect_unique_boundaries(d::IntervalCensored, x::AbstractVector{<:Real})
    T = promote_type(eltype(x), eltype(d.boundaries))

    boundaries = T[]
    if is_regular_intervals(d)
        interval = interval_width(d)
        for xi in x
            lower = floor_to_interval(xi, interval)
            push!(boundaries, T(lower), T(lower + interval))
        end
    else
        for xi in x
            lower, upper = get_interval_bounds(d, xi)
            if !isnan(lower) && !isnan(upper)
                push!(boundaries, T(lower), T(upper))
            end
        end
    end

    return sort(unique(boundaries))
end

"""
    _lookup_boundary_cdf(boundaries, cdf_values, b)

Look up the cached CDF for boundary `b` in the sorted, unique `boundaries`
vector via `searchsortedfirst`, returning the matching `cdf_values` entry.
The concretely-typed parallel arrays plus an index lookup keep the boundary
CDF cache type-stable so the AD tangent is tracked through it (#699).
"""
function _lookup_boundary_cdf(boundaries::AbstractVector, cdf_values::AbstractVector, b)
    idx = searchsortedfirst(boundaries, b)
    return cdf_values[idx]
end

"""
    _compute_boundary_cdfs(d::IntervalCensored, boundaries)

Evaluate the boundary CDF once per unique boundary, returning a vector
parallel to the sorted unique `boundaries`. `cdf_ad_safe` keeps the
`Gamma` path differentiable (see #257). CDF values keep their natural type
so the AD tangent is not stripped. Boundaries at or below `minimum(dist)` /
at or above `maximum(dist)` get the literal `0` / `1` (typed via
`partype`) instead of an evaluation, mirroring the scalar [`pdf`](@ref)
guard; evaluating `cdf_ad_safe` at a degenerate boundary (e.g. `LogNormal`
at `0`) would poison the reverse sweep with a `-Inf`/`NaN` adjoint (#699).
"""
function _compute_boundary_cdfs(d::IntervalCensored, boundaries::AbstractVector)
    dist = get_dist(d)
    dist_min = minimum(dist)
    dist_max = maximum(dist)
    z = zero(_partype(dist))
    return map(boundaries) do b
        if b <= dist_min
            z
        elseif b >= dist_max
            z + one(z)
        else
            _cdf_ad_safe(dist, b)
        end
    end
end

"""
    _compute_pdfs_with_cache(d, x, boundaries, cdf_values)

Compute PDFs efficiently using the cached boundary CDFs held in the
parallel arrays `boundaries` (sorted, unique) and `cdf_values`.

Uses the same boundary case handling as the scalar method.
"""
function _compute_pdfs_with_cache(
        d::IntervalCensored, x::AbstractVector{<:Real},
        boundaries::AbstractVector, cdf_values::AbstractVector
    )
    # Get distribution bounds once for boundary case handling
    dist_min = minimum(get_dist(d))
    dist_max = maximum(get_dist(d))

    return map(x) do xi
        lower, upper = get_interval_bounds(d, xi)

        if isnan(lower) || isnan(upper)
            return zero(promote_type(eltype(x), eltype(d)))
        end

        # Handle boundary cases for distributions with bounded support
        # For lower bound at or below distribution minimum, CDF is 0
        cdf_lower = lower <= dist_min ? zero(promote_type(eltype(x), eltype(d))) :
            _lookup_boundary_cdf(boundaries, cdf_values, lower)

        # For upper bound at or above distribution maximum, CDF is 1
        cdf_upper = upper >= dist_max ? one(promote_type(eltype(x), eltype(d))) :
            _lookup_boundary_cdf(boundaries, cdf_values, upper)

        return max(cdf_upper - cdf_lower, zero(cdf_upper))
    end
end

@doc "

Compute probability masses for an array of values using optimised vectorisation.

This method collects unique interval boundaries, computes CDFs once, then uses
cached values for efficient PDF computation across the array.

See also: [`pdf`](@ref), [`logpdf`](@ref)
"
function pdf(d::IntervalCensored, x::AbstractVector{<:Real})
    # Collect all unique boundaries needed
    boundaries = _collect_unique_boundaries(d, x)

    # Handle empty boundaries case (all x values outside intervals)
    T = promote_type(eltype(x), eltype(d.boundaries))
    if isempty(boundaries)
        return fill(zero(T), length(x))
    end

    # CDF once per unique boundary, stored parallel to `boundaries` for a
    # `searchsortedfirst` lookup (concretely typed for AD, #699).
    cdf_values = _compute_boundary_cdfs(d, boundaries)

    # Use cached values to compute PDFs efficiently
    return _compute_pdfs_with_cache(d, x, boundaries, cdf_values)
end

@doc "

Compute log probability masses for an array of values using optimised PDF computation.

See also: [`pdf`](@ref), [`logpdf`](@ref)
"
function logpdf(d::IntervalCensored, x::AbstractVector{<:Real})
    # Use vectorised PDF computation then handle logs with proper error handling
    pdf_vals = pdf(d, x)

    # Derive the log-pdf type from the pdf values, not `eltype(d)`: under AD
    # `pdf_val` is a tracked number and the value type would strip it (#699).
    return map(zip(x, pdf_vals)) do (xi, pdf_val)
        if !insupport(d, xi)
            oftype(log(pdf_val), -Inf)
        else
            log(pdf_val)
        end
    end
end

# Internal function for efficient cdf/logcdf computation
function _interval_cdf(d::IntervalCensored, x::Real, f::Function)
    # Handle edge cases first
    if x < minimum(get_dist(d))
        return f === logcdf ? -Inf : 0.0
    elseif x >= maximum(get_dist(d))
        return f === logcdf ? 0.0 : 1.0
    end

    # Route through the AD-safe helpers so the `Gamma` path stays
    # differentiable rather than hitting `gamma_inc` directly (#257).
    f_safe = f === logcdf ? _logcdf_ad_safe : _cdf_ad_safe

    if is_regular_intervals(d)
        # For regular intervals, use floor behavior from Discretised
        discretised_x = floor_to_interval(x, interval_width(d))
        return f_safe(get_dist(d), discretised_x)
    else
        # For arbitrary intervals, use the lower bound of the
        # containing interval
        idx = find_interval_index(x, d.boundaries)
        if idx == 0
            return f === logcdf ? -Inf : 0.0
        elseif idx >= length(d.boundaries)
            return f_safe(get_dist(d), d.boundaries[end])
        else
            return f_safe(get_dist(d), d.boundaries[idx])
        end
    end
end

@doc "

Compute the cumulative distribution function.

See also: [`logcdf`](@ref)
"
function cdf(d::IntervalCensored, x::Real)
    return _interval_cdf(d, x, cdf)
end

@doc "

Compute the log cumulative distribution function.

See also: [`cdf`](@ref)
"
function logcdf(d::IntervalCensored, x::Real)
    return _interval_cdf(d, x, logcdf)
end

function ccdf(d::IntervalCensored, x::Real)
    return 1 - cdf(d, x)
end

function logccdf(d::IntervalCensored, x::Real)
    # Use log1mexp for numerical stability: log(1 - exp(logcdf))
    logcdf_val = logcdf(d, x)

    # Handle edge cases
    if logcdf_val == -Inf
        return 0.0  # log(1) when CDF = 0
    elseif logcdf_val >= 0.0
        return -Inf  # log(0) when CDF = 1
    end

    return log1mexp(logcdf_val)
end

#### Sampling

@doc "

Generate a random sample by discretising a sample from the underlying
distribution.

See also: [`quantile`](@ref)
"
function Base.rand(rng::AbstractRNG, d::IntervalCensored)
    # Sample once from the underlying distribution
    x = rand(rng, get_dist(d))

    if is_regular_intervals(d)
        # Discretise to regular intervals
        return floor_to_interval(x, interval_width(d))
    else
        # Find which arbitrary interval contains x
        idx = find_interval_index(x, d.boundaries)
        if idx == 0 || idx >= length(d.boundaries)
            # Outside intervals - this shouldn't happen if dist is properly
            # bounded
            # Return closest boundary
            return idx == 0 ? d.boundaries[1] : d.boundaries[end]
        else
            return d.boundaries[idx]
        end
    end
end

#### Quantile function

@doc "

Compute the quantile using numerical optimization.

The returned quantile respects the interval structure:
- For regular intervals: quantiles are multiples of the interval width
- For arbitrary intervals: quantiles correspond to interval boundary values

See also: [`cdf`](@ref)
"
function quantile(d::IntervalCensored, p::Real)
    # Snap the continuous solve onto the interval structure.
    postprocess = function (q)
        return if is_regular_intervals(d)
            floor_to_interval(q, interval_width(d))
        else
            find_interval_boundary(q, d.boundaries)
        end
    end
    # Seed from the underlying quantile; a `p` outside [0, 1] or NaN falls
    # through to `quantile_by_optimization`'s own validation.
    guess = 0 <= p <= 1 ? _initial_quantile(get_dist(d), p) : float(p)
    return quantile_by_optimization(d, p, [guess]; postprocess = postprocess)
end

# Sampler method for efficient sampling
sampler(d::IntervalCensored) = d
