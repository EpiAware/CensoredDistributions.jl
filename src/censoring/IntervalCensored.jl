@doc "

Interval-censored distribution where continuous values are observed only within
intervals.

Supports both:
- Regular intervals: fixed-width intervals (e.g., daily reporting)
- Arbitrary intervals: custom interval boundaries

"
struct IntervalCensored{D, T} <:
    UnivariateDistribution{Discrete}
    "The underlying continuous distribution"
    dist::D
    "Either a scalar (regular intervals) or vector (boundaries for arbitrary
    intervals)"
    boundaries::T

    function IntervalCensored(dist::D, interval::Real) where {D}
        _check_dist(dist, "dist")
        _check_not_censored(dist)
        interval > 0 || throw(ArgumentError("Interval width must be positive"))
        return new{D, typeof(interval)}(dist, interval)
    end

    function IntervalCensored(
            dist::D, boundaries::AbstractVector{<:Real}
        ) where {D}
        _check_dist(dist, "dist")
        _check_not_censored(dist)
        length(boundaries) >= 2 ||
            throw(ArgumentError("Must provide at least 2 interval boundaries"))
        issorted(boundaries) ||
            throw(ArgumentError("Interval boundaries must be sorted"))
        all(diff(boundaries) .> 0) ||
            throw(
            ArgumentError("Interval boundaries must be strictly increasing")
        )

        # Own the boundaries: a caller's constant array stored next to an
        # active `dist` breaks strict Enzyme activity analysis.
        return new{D, typeof(boundaries)}(dist, copy(boundaries))
    end
end

# `Distributions.censored` puts mass on its bounds, which differencing the CDF
# would place in the wrong interval.
_check_not_censored(dist) = nothing
function _check_not_censored(::Distributions.Censored)
    throw(
        ArgumentError(
            "interval_censored does not take a censored distribution; " *
                "censor after it, as in " *
                "`censored(interval_censored(dist, interval); upper)`"
        )
    )
end

@doc "

Construct an interval-censored distribution with regular intervals.

Creates a distribution where observations are censored to regular intervals of
width `interval`, starting from 0. For example, with `interval=1`, observations
fall into [0,1), [1,2), [2,3), etc.

# Arguments
- `dist`: The underlying distribution. A discrete one, such as a `Poisson`, is
  grouped into the intervals.
- `interval`: Width of regular intervals (must be positive)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 1.0);  # daily reporting intervals

julia> round(pdf(d, 5.0); digits = 4)  # mass of the interval containing 5
0.1915

julia> quantile(d, 0.25)  # 25th percentile, an interval boundary
3.0
```
"
function interval_censored(dist, interval::Real)
    return IntervalCensored(dist, interval)
end

@doc "

Construct an interval-censored distribution with arbitrary intervals.

Creates a distribution where observations are censored to specified intervals
defined by the boundaries. For example, with `boundaries=[0, 2, 5, 10]`,
observations fall into [0,2), [2,5), or [5,10), each recorded at its interval's
start.

Mass outside the boundaries is kept rather than dropped: values below the first
boundary are recorded at the first boundary, and values at or above the last
boundary at the last boundary. With `[0, 2, 5, 10]` the masses sit on 0, 2, 5
and 10 and sum to one (to the occurrence probability for a defective law), and
`pdf`, `cdf`, `rand` and `quantile` all use this convention.

# Arguments
- `dist`: The underlying distribution. A discrete one, such as a `Poisson`, is
  grouped into the intervals.
- `boundaries`: Vector of interval boundaries (must be sorted and strictly
  increasing, minimum length 2)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> age_groups = [0, 18, 65, 100];

julia> age_dist = interval_censored(Normal(40, 20), age_groups);

julia> quantile(age_dist, 0.75)  # 75th percentile, a boundary value
18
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

The support of an interval-censored law with arbitrary boundaries: the
boundaries themselves.

Each interval's mass sits on its start, and the mass below the first and above
the last boundary sits on those boundaries, so the atoms are exactly the
boundary vector passed to [`interval_censored`](@ref). For regular intervals
use [`interval_width`](@ref).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(40, 20), [0, 18, 65, 100]);

julia> support(d)
4-element Vector{Int64}:
   0
  18
  65
 100
```
"""
function Distributions.support(
        d::IntervalCensored{D, <:AbstractVector}
    ) where {D}
    return d.boundaries
end

# Floor value to interval
function _floor_to_interval(x::Real, interval::Real)
    return floor(x / interval) * interval
end

# Find which interval contains x for arbitrary intervals
function _find_interval_index(x::Real, intervals::AbstractVector)
    if x < intervals[1]
        return 0  # Before first interval
    elseif x >= intervals[end]
        return length(intervals)  # After last interval
    else
        # Binary search for efficiency
        return searchsortedlast(intervals, x)
    end
end

# The left boundary of the interval containing `x`, clamped to the first and
# last boundaries outside them.
function _find_interval_boundary(x::Real, intervals::AbstractVector)
    idx = _find_interval_index(x, intervals)
    if idx == 0
        return intervals[1]  # First boundary
    elseif idx >= length(intervals)
        return intervals[end]  # Last boundary
    else
        return intervals[idx]  # Left boundary of containing interval
    end
end

# Shared interval-bounds helpers for both `IntervalCensored` and
# `_SecondaryConditional`.
function _interval_bounds(width::Real, x::Real)
    lower = _floor_to_interval(x, width)
    return (lower, lower + width)
end
function _interval_bounds(boundaries::AbstractVector, x::Real)
    idx = _find_interval_index(x, boundaries)
    if idx == 0 || idx == length(boundaries)
        T = float(promote_type(typeof(x), eltype(boundaries)))
        return (T(NaN), T(NaN))
    end
    return (boundaries[idx], boundaries[idx + 1])
end

# The range of the underlying law whose mass is recorded at `x`'s interval
# start. With arbitrary boundaries the mass below the second boundary sits on
# the first, and the mass at or above the last boundary sits on the last,
# matching where `rand` puts draws that fall outside the boundaries.
function _get_interval_bounds(d::IntervalCensored, x::Real)
    lower, upper = _mass_bounds(d.boundaries, x)
    return _below(d.dist, lower), _below(d.dist, upper)
end

# The point at which the inner CDF gives the mass strictly below `b`. That is
# `b` for a continuous law. A discrete law can have mass on `b`, so it is the
# next number down, with a floor on the step so it is not lost at zero.
function _below(dist, b)
    (_is_discrete(dist) && isfinite(b)) || return b
    return b - eps(max(abs(float(b)), one(float(b))))
end
_is_discrete(::DiscreteUnivariateDistribution) = true
_is_discrete(::Distribution) = false
# A duck-typed law says it is discrete by drawing integers.
_is_discrete(dist) = eltype(typeof(dist)) <: Integer

_mass_bounds(width::Real, x::Real) = _interval_bounds(width, x)
function _mass_bounds(boundaries::AbstractVector, x::Real)
    T = float(promote_type(typeof(x), eltype(boundaries)))
    isnan(x) && return (T(NaN), T(NaN))
    idx = _find_interval_index(x, boundaries)
    idx == 0 && return (T(NaN), T(NaN))
    idx == 1 && return (T(-Inf), T(boundaries[2]))
    idx >= length(boundaries) && return (T(boundaries[end]), T(Inf))
    return (T(boundaries[idx]), T(boundaries[idx + 1]))
end

# Distribution interface methods
function params(d::IntervalCensored)
    return (_params(get_dist(d))..., d.boundaries)
end

Base.eltype(::Type{<:IntervalCensored{D, T}}) where {D, T} = _dist_eltype(D)
function Distributions.partype(d::IntervalCensored)
    return promote_type(
        _partype(get_dist(d)), _numeric_partype(eltype(d.boundaries))
    )
end

function minimum(d::IntervalCensored)
    cont_min = minimum(get_dist(d))
    if is_regular_intervals(d)
        return _floor_to_interval(cont_min, interval_width(d))
    else
        # Find first interval that could contain values
        idx = _find_interval_index(cont_min, d.boundaries)
        return idx > 0 ? d.boundaries[idx] : d.boundaries[1]
    end
end

function maximum(d::IntervalCensored)
    cont_max = maximum(get_dist(d))
    if is_regular_intervals(d)
        return _floor_to_interval(cont_max, interval_width(d))
    else
        # The start of the interval containing the top of the support; mass at
        # or above the last boundary sits on the last boundary.
        idx = _find_interval_index(cont_max, d.boundaries)
        return idx == 0 ? d.boundaries[1] : d.boundaries[idx]
    end
end

function insupport(d::IntervalCensored, x::Real)
    # Each interval's mass sits on its start, so `x` is in the support when the
    # interval containing it overlaps the inner support. Testing the inner
    # support at `x` itself would drop a first interval that the inner support
    # starts inside (e.g. a shifted delay on [0.5, Inf) censored to [0, 1)).
    lower, upper = _get_interval_bounds(d, x)
    (isnan(lower) || isnan(upper)) && return false
    dist = get_dist(d)
    return upper > minimum(dist) && lower <= maximum(dist)
end

#### Probability functions

@doc "

Compute the probability mass for the interval containing `x`.

See also: [`logpdf`](@ref), [`cdf`](@ref)
"
function pdf(d::IntervalCensored, x::Real)
    lower, upper = _get_interval_bounds(d, x)
    if isnan(lower) || isnan(upper) || _keeps_no_mass(get_dist(d))
        return zero(float(_partype(d)))
    end

    # Handle boundary cases for distributions with bounded support
    dist_min = minimum(get_dist(d))
    dist_max = maximum(get_dist(d))

    # For lower bound at or below distribution minimum, CDF is 0.
    # `cdf_ad_safe` routes `Gamma` through `_gamma_cdf` so the boundary
    # CDF stays differentiable; stock `cdf(Gamma, x)` hits `gamma_inc`,
    # which no AD backend can push `Dual`/tracked numbers through.
    z = zero(_partype(get_dist(d)))
    cdf_lower = lower <= dist_min ? z : _cdf_ad_safe(get_dist(d), lower)

    # At or above the top of the support the CDF is the total mass: one, or the
    # occurrence probability of a defective law.
    # In the upper tail the CDFs round to one, so difference the survival
    # functions instead (a defective law's non-occurrence mass cancels).
    if cdf_lower > 0.5
        s_lower = _ccdf_ad_safe(get_dist(d), lower)
        s_upper = upper >= dist_max ?
            z + (1 - _total_mass(get_dist(d))) :
            _ccdf_ad_safe(get_dist(d), upper)
        return max(s_lower - s_upper, zero(s_lower))
    end

    cdf_upper = upper >= dist_max ? z + _total_mass(get_dist(d)) :
        _cdf_ad_safe(get_dist(d), upper)

    return max(cdf_upper - cdf_lower, zero(cdf_upper))
end

@doc "

Compute the log probability mass for the interval containing `x`.

See also: [`pdf`](@ref), [`logcdf`](@ref)
"
function logpdf(d::IntervalCensored, x::Real)
    mass = pdf(d, x)
    insupport(d, x) || return oftype(log(mass), -Inf)
    return mass <= 0 ? _log_underflowed_mass(d, x) : log(mass)
end

# Whether a law is truncated to a range that holds none of its mass, so that
# every value is impossible. Its values divide by that mass, so callers check
# this first: reverse mode gives a `NaN` gradient even for an unused division.
# A mass of `NaN` is not none: it is passed on, so a failed calculation shows.
_keeps_no_mass(dist) = false
_keeps_no_mass(dist::Truncated) = dist.tp <= 0

# The log mass of the interval containing `x` when the mass itself underflows
# to zero: the difference of the log tail probabilities, taken in whichever
# tail the interval lies. A mass that is still zero gives a constant `-Inf`,
# because differentiating `log` at zero would give a `NaN` gradient.
function _log_underflowed_mass(d::IntervalCensored, x::Real)
    lower, upper = _get_interval_bounds(d, x)
    dist = get_dist(d)
    dist isa Truncated && dist.logtp <= -Inf && return oftype(dist.logtp, -Inf)
    # A bound at or past the edge of the support is not evaluated, because the
    # log tail probability there is constant but can have a `NaN` gradient.
    at_min = lower <= minimum(dist)
    if at_min || _logcdf_ad_safe(dist, lower) < -log(2)
        outer = _logcdf_ad_safe(dist, upper)
        inner = at_min ? oftype(outer, -Inf) : _logcdf_ad_safe(dist, lower)
    else
        outer = _logccdf_ad_safe(dist, lower)
        inner = upper >= maximum(dist) ?
            oftype(outer, log1p(-_total_mass(dist))) :
            _logccdf_ad_safe(dist, upper)
    end
    outer <= inner && return oftype(outer, -Inf)
    return isinf(inner) ? outer : logsubexp(outer, inner)
end

#### Vectorised PDF optimization

@doc """
    _collect_unique_boundaries(d::IntervalCensored, x::AbstractVector)

Collect all unique interval boundaries needed for vectorised PDF computation.

Returns a sorted vector of unique boundaries with appropriate type promotion.
The boundaries are functions of the (constant) lags and the interval spec, not
the distribution's AD parameters, so AD rules mark this non-differentiable (the
`unique`/sort internals are never traced); see the AD extensions.
"""
function _collect_unique_boundaries(
        d::IntervalCensored, x::AbstractVector{<:Real}
    )
    T = float(promote_type(eltype(x), eltype(d.boundaries)))

    boundaries = T[]
    for xi in x
        lower, upper = _get_interval_bounds(d, xi)
        if !isnan(lower) && !isnan(upper)
            push!(boundaries, T(lower), T(upper))
        end
    end

    return sort(unique(boundaries))
end

@doc """
    _lookup_boundary_cdf(boundaries, cdf_values, b)

Look up the cached CDF for boundary `b` in the sorted, unique `boundaries`
vector via `searchsortedfirst`, returning the matching `cdf_values` entry.
The concretely-typed parallel arrays plus an index lookup keep the boundary
CDF cache type-stable so the AD tangent is tracked through it.
"""
function _lookup_boundary_cdf(
        boundaries::AbstractVector, cdf_values::AbstractVector, b
    )
    idx = searchsortedfirst(boundaries, b)
    return cdf_values[idx]
end

@doc """
    _compute_boundary_cdfs(d::IntervalCensored, boundaries)

Evaluate the boundary CDF once per unique boundary, returning a vector
parallel to the sorted unique `boundaries`. Masses are then differences of
these values, as primarycensored's `dprimarycensored` evaluates the CDF once
on a grid and differences it
(https://primarycensored.epinowcast.org/reference/dprimarycensored.html).
The interior boundaries are evaluated in one call to `_batched_cdf`, which
for a uniform primary event shares the delay CDF between adjacent windows,
following Jessica Cox's WrenOpt in
JuliaBayes/Wren.jl.

`cdf_ad_safe` keeps the `Gamma` path differentiable. CDF values keep their
natural type so the AD tangent is not stripped. Boundaries at or below
`minimum(dist)` / at or above `maximum(dist)` get the literal `0` / `1`
(typed via `partype`) instead of an evaluation, mirroring the scalar
[`pdf`](@ref) guard; evaluating `cdf_ad_safe` at a degenerate boundary (e.g.
`LogNormal` at `0`) would poison the reverse sweep with a `-Inf`/`NaN`
adjoint.
"""
function _compute_boundary_cdfs(d::IntervalCensored, boundaries::AbstractVector)
    dist = get_dist(d)
    dist_min = minimum(dist)
    dist_max = maximum(dist)
    z = zero(_partype(dist))
    # The boundaries inside the support, evaluated together so a closed form
    # can share work between adjacent windows (see `_batched_cdf`).
    inner = _interior_boundaries(boundaries, dist_min, dist_max)
    # Plain loops here and below rather than `map` with a closure: a closure
    # holds constant data next to the active law, which strict Enzyme rejects.
    if isempty(inner)
        out = Vector{typeof(z)}(undef, length(boundaries))
        for i in eachindex(boundaries)
            out[i] = boundaries[i] <= dist_min ? z : z + _total_mass(dist)
        end
        return out
    end
    vals = _batched_cdf(dist, inner)
    # The vector holds both `z` and the CDF values, so it is typed by both.
    out = Vector{promote_type(typeof(z), eltype(vals))}(
        undef, length(boundaries)
    )
    k = 1
    for i in eachindex(boundaries)
        b = boundaries[i]
        out[i] = _boundary_value(dist, b, dist_min, dist_max, z, vals, k)
        k += b > dist_min && b < dist_max
    end
    return out
end

# The boundary CDF: `z` at or below the support, the total mass at or above
# it, and otherwise the `k`th batched interior value.
function _boundary_value(dist, b, dist_min, dist_max, z, vals, k)
    b <= dist_min && return z
    b >= dist_max && return z + _total_mass(dist)
    return vals[k]
end

# The sorted boundaries strictly inside `(dist_min, dist_max)`.
function _interior_boundaries(boundaries, dist_min, dist_max)
    inner = similar(boundaries, 0)
    for b in boundaries
        b > dist_min && b < dist_max && push!(inner, b)
    end
    return inner
end

# Uniform-window primary censoring of a delay with a closed form, under the
# closed-form solver. ConvolvedDistributions' batched `cdf` for it reuses the
# delay CDF at the lower end of a window when that is the upper end of the
# previous one, so a grid of boundaries spaced by the window width costs one
# delay CDF each. Other delays, including duck-typed ones, keep the
# per-boundary loop, whose values the scalar methods share.
const _UniformWindowDelay = Union{
    Gamma, LogNormal, Weibull, Exponential, Normal, Beta, Erlang, Chisq,
}

const _UniformWindowPrimaryCensored = PrimaryCensored{
    <:_UniformWindowDelay, <:Uniform, <:Convolved{<:Any, <:AnalyticalSolver},
}

const _GammaUniformPrimaryCensored = PrimaryCensored{
    <:Gamma, <:Uniform, <:Convolved{<:Any, <:AnalyticalSolver},
}

@doc """
    _batched_cdf(dist, xs)

The CDF of `dist` at each of the sorted, non-empty interior boundaries `xs`,
equal to `_cdf_ad_safe(dist, x)` at each point. A uniform-window
primary-censored law, or one truncated, is evaluated in one batched call that
shares work between adjacent windows.
"""
function _batched_cdf(dist, xs::AbstractVector)
    v1 = _cdf_ad_safe(dist, xs[1])
    out = Vector{typeof(v1)}(undef, length(xs))
    out[1] = v1
    for i in 2:length(xs)
        out[i] = _cdf_ad_safe(dist, xs[i])
    end
    return out
end

function _batched_cdf(dist::_UniformWindowPrimaryCensored, xs::AbstractVector)
    return cdf(dist.convolved, xs)
end

# Distributions' `cdf(::Truncated, x)` applied to the batched untruncated CDF.
function _batched_cdf(
        dist::Truncated{<:_UniformWindowPrimaryCensored}, xs::AbstractVector
    )
    u = _batched_cdf(dist.untruncated, xs)
    v1 = _truncated_cdf(dist, xs[1], u[1])
    out = Vector{typeof(v1)}(undef, length(xs))
    out[1] = v1
    for i in 2:length(xs)
        out[i] = _truncated_cdf(dist, xs[i], u[i])
    end
    return out
end

function _truncated_cdf(d::Truncated, x, cdf_untruncated)
    result = clamp((cdf_untruncated - d.lcdf) / d.tp, 0, 1)
    return if d.lower !== nothing && x < d.lower
        zero(result)
    elseif d.upper !== nothing && x >= d.upper
        one(result)
    else
        result
    end
end

function _truncated_ccdf(d::Truncated, x, cdf_untruncated)
    result = clamp((d.ucdf - cdf_untruncated) / d.tp, 0, 1)
    return if d.lower !== nothing && x <= d.lower
        one(result)
    elseif d.upper !== nothing && x > d.upper
        zero(result)
    else
        result
    end
end

@doc """
    _batched_ccdf(dist, xs)

The survival function of `dist` at each of the sorted, non-empty boundaries
`xs`, equal to `_ccdf_ad_safe(dist, x)` at each point. A Gamma uniform-window
primary-censored law shares work between adjacent windows, and a truncated
uniform-window law reads its survival function from the batched untruncated
CDF, as Distributions' `ccdf(::Truncated, x)` does.
"""
function _batched_ccdf(dist, xs::AbstractVector)
    v1 = _ccdf_ad_safe(dist, xs[1])
    out = Vector{typeof(v1)}(undef, length(xs))
    out[1] = v1
    for i in 2:length(xs)
        out[i] = _ccdf_ad_safe(dist, xs[i])
    end
    return out
end

function _batched_ccdf(dist::_GammaUniformPrimaryCensored, xs::AbstractVector)
    return ConvolvedDistributions.uniform_window_ccdf(
        dist.dist, dist.primary_event, xs
    )
end

function _batched_ccdf(
        dist::Truncated{<:_UniformWindowPrimaryCensored}, xs::AbstractVector
    )
    u = _batched_cdf(dist.untruncated, xs)
    v1 = _truncated_ccdf(dist, xs[1], u[1])
    out = Vector{typeof(v1)}(undef, length(xs))
    out[1] = v1
    for i in 2:length(xs)
        out[i] = _truncated_ccdf(dist, xs[i], u[i])
    end
    return out
end

@doc """
    _compute_boundary_ccdfs(d::IntervalCensored, boundaries, cdf_values)

Evaluate the survival function at each boundary whose cached CDF is above one
half, returning a vector parallel to `boundaries`. Masses in the upper tail
difference these, since the CDFs there round to one. Other boundaries hold
`1 - cdf`, which is never used for a mass.
"""
function _compute_boundary_ccdfs(
        d::IntervalCensored, boundaries::AbstractVector,
        cdf_values::AbstractVector
    )
    dist = get_dist(d)
    dist_max = maximum(dist)
    # The upper-tail boundaries inside the support, evaluated together.
    tail = similar(boundaries, 0)
    for i in eachindex(boundaries, cdf_values)
        cdf_values[i] > 0.5 && boundaries[i] < dist_max &&
            push!(tail, boundaries[i])
    end
    out = similar(cdf_values)
    for i in eachindex(boundaries, cdf_values)
        c = cdf_values[i]
        out[i] = c > 0.5 && boundaries[i] >= dist_max ?
            1 - _total_mass(dist) + zero(c) : 1 - c
    end
    # Strict Enzyme rejects an empty survival vector standing in for this.
    isempty(tail) && return out
    survival = _batched_ccdf(dist, tail)
    k = 0
    for i in eachindex(boundaries, cdf_values)
        if cdf_values[i] > 0.5 && boundaries[i] < dist_max
            k += 1
            out[i] = survival[k]
        end
    end
    return out
end

@doc """
    _compute_pdfs_with_cache(d, x, boundaries, cdf_values[, ccdf_values])

Compute PDFs efficiently using the cached boundary CDFs held in the
parallel arrays `boundaries` (sorted, unique) and `cdf_values`.
Masses in the upper tail use `ccdf_values`, from
[`_compute_boundary_ccdfs`](@ref) by default.

Uses the same boundary case handling as the scalar method.
"""
function _compute_pdfs_with_cache(
        d::IntervalCensored, x::AbstractVector{<:Real},
        boundaries::AbstractVector, cdf_values::AbstractVector,
        ccdf_values::AbstractVector = _compute_boundary_ccdfs(
            d, boundaries, cdf_values
        )
    )
    # Get distribution bounds once for boundary case handling
    dist_min = minimum(get_dist(d))
    dist_max = maximum(get_dist(d))

    T = promote_type(eltype(x), eltype(d), eltype(cdf_values))
    out = Vector{T}(undef, length(x))
    for i in eachindex(x)
        out[i] = _cached_mass(
            d, x[i], boundaries, cdf_values, ccdf_values,
            dist_min, dist_max, T
        )
    end
    return out
end

function _cached_mass(
        d, xi, boundaries, cdf_values, ccdf_values, dist_min, dist_max,
        ::Type{T}
    ) where {T}
    lower, upper = _get_interval_bounds(d, xi)
    (isnan(lower) || isnan(upper)) && return zero(T)

    # Handle boundary cases for distributions with bounded support
    # For lower bound at or below distribution minimum, CDF is 0
    cdf_lower = lower <= dist_min ? zero(T) :
        _lookup_boundary_cdf(boundaries, cdf_values, lower)

    # In the upper tail difference the cached survival functions, as in the
    # scalar method.
    if cdf_lower > 0.5
        s_lower = _lookup_boundary_cdf(boundaries, ccdf_values, lower)
        s_upper = upper >= dist_max ?
            one(T) * (1 - _total_mass(get_dist(d))) :
            _lookup_boundary_cdf(boundaries, ccdf_values, upper)
        return max(s_lower - s_upper, zero(s_lower))
    end

    # At or above the top of the support the CDF is the total mass
    cdf_upper = upper >= dist_max ? one(T) * _total_mass(get_dist(d)) :
        _lookup_boundary_cdf(boundaries, cdf_values, upper)

    return max(cdf_upper - cdf_lower, zero(cdf_upper))
end

@doc "

Compute probability masses for an array of values using optimised vectorisation.

This method collects the unique interval boundaries, evaluates the CDF once at
each and differences the cached values, as primarycensored's
`dprimarycensored` does on a grid. For a uniform primary event the delay CDF
is also shared between adjacent windows, following Jessica Cox's WrenOpt
in JuliaBayes/Wren.jl.

See also: [`pdf`](@ref), [`logpdf`](@ref)
"
function pdf(d::IntervalCensored, x::AbstractVector{<:Real})
    # Collect all unique boundaries needed
    boundaries = _collect_unique_boundaries(d, x)

    # Handle empty boundaries case (all x values outside intervals)
    T = float(promote_type(eltype(x), eltype(d.boundaries)))
    if isempty(boundaries)
        return fill(zero(T), length(x))
    end
    if _keeps_no_mass(get_dist(d))
        return fill(zero(promote_type(T, _partype(d))), length(x))
    end

    # CDF once per unique boundary, stored parallel to `boundaries` for a
    # `searchsortedfirst` lookup (concretely typed for AD).
    cdf_values = _compute_boundary_cdfs(d, boundaries)

    # Use cached values to compute PDFs efficiently
    return _compute_pdfs_with_cache(d, x, boundaries, cdf_values)
end

@doc "

Compute log probability masses for an array of values using optimised PDF
computation.

See also: [`pdf`](@ref), [`logpdf`](@ref)
"
function logpdf(d::IntervalCensored, x::AbstractVector{<:Real})
    # Use vectorised PDF computation then handle logs with proper error handling
    pdf_vals = pdf(d, x)

    # Derive the log-pdf type from the pdf values, not `eltype(d)`: under AD
    # `pdf_val` is a tracked number and the value type would strip it.
    out = similar(pdf_vals, typeof(log(zero(eltype(pdf_vals)))))
    for i in eachindex(x, pdf_vals)
        out[i] = if !insupport(d, x[i])
            -Inf
        elseif pdf_vals[i] <= 0
            _log_underflowed_mass(d, x[i])
        else
            log(pdf_vals[i])
        end
    end
    return out
end

# Where the inner CDF gives the mass up to the end of the interval containing
# `x`, or `nothing` below the first boundary.
# The interval-censored law puts each interval's mass on its start, so its CDF
# at `x` is the inner CDF at the end of the interval containing `x`.
function _interval_upper(d::IntervalCensored, x::Real)
    if is_regular_intervals(d)
        w = interval_width(d)
        return _below(d.dist, _floor_to_interval(x, w) + w)
    end
    b = d.boundaries
    idx = _find_interval_index(x, b)
    idx == 0 && return nothing
    idx >= length(b) && return oftype(float(b[end]), Inf)
    return _below(d.dist, b[idx + 1])
end

# The total mass of the underlying law: one, or a defective law's occurrence
# probability.
_total_mass(dist) = ConvolvedDistributions.occurrence_probability(dist)

# Internal function for efficient cdf/logcdf computation
function _interval_cdf(d::IntervalCensored, x::Real, f::Function)
    T = float(_partype(d))
    below = T(f === logcdf ? -Inf : 0)
    # Route through the AD-safe helpers so the `Gamma` path stays
    # differentiable rather than hitting `gamma_inc` directly.
    f_safe = f === logcdf ? _logcdf_ad_safe : _cdf_ad_safe
    dist = get_dist(d)
    u = _interval_upper(d, x)
    u === nothing && return below
    u <= minimum(dist) && return below
    # At or past the top of the support the CDF is the inner law's total
    # mass: one, or the occurrence probability of a defective law.
    if u >= maximum(dist)
        total = _total_mass(dist)
        return zero(T) + (f === logcdf ? log(total) : total)
    end
    return f_safe(dist, u)
end

@doc "

Compute the cumulative distribution function, `P(Y <= x)`.

Each interval's mass sits on its start, so the CDF at `x` is the underlying
CDF at the end of the interval containing `x`. It agrees with the sum of
[`pdf`](@ref) over the interval starts up to `x`.

See also: [`logcdf`](@ref)
"
function cdf(d::IntervalCensored, x::Real)
    return _interval_cdf(d, x, cdf)
end

@doc "

Compute the cumulative distribution function at each value of `x`.

Each value equals the scalar [`cdf`](@ref). The underlying CDF is evaluated
once per unique interval end, in one batched call, as primarycensored's
`dprimarycensored` evaluates the CDF once on a grid. For a uniform primary
event the delay CDF is also shared between adjacent windows, following
Jessica Cox's WrenOpt in JuliaBayes/Wren.jl.

See also: [`pdf`](@ref)
"
function cdf(d::IntervalCensored, x::AbstractVector{<:Real})
    T = promote_type(eltype(x), eltype(d.boundaries))
    # The end of the interval containing each value, or `NaN` below the
    # first boundary.
    ends = Vector{float(T)}(undef, length(x))
    for i in eachindex(x)
        u = _interval_upper(d, x[i])
        ends[i] = u === nothing ? oftype(float(zero(T)), NaN) : u
    end
    boundaries = float(T)[]
    for u in ends
        isnan(u) || push!(boundaries, u)
    end
    boundaries = sort(unique(boundaries))
    isempty(boundaries) && return zeros(float(T), length(x))
    cdf_values = _compute_boundary_cdfs(d, boundaries)
    R = promote_type(float(T), eltype(cdf_values))
    out = Vector{R}(undef, length(x))
    for i in eachindex(x, ends)
        u = ends[i]
        out[i] = isnan(u) ? zero(R) :
            _lookup_boundary_cdf(boundaries, cdf_values, u)
    end
    return out
end

@doc "

Compute the log cumulative distribution function.

See also: [`cdf`](@ref)
"
function logcdf(d::IntervalCensored, x::Real)
    return _interval_cdf(d, x, logcdf)
end

# The survival functions read the underlying law's log survival, since
# `1 - cdf` rounds to zero in the upper tail, where a record right-censored
# late in follow-up lies.
ccdf(d::IntervalCensored, x::Real) = exp(logccdf(d, x))

function logccdf(d::IntervalCensored, x::Real)
    dist = get_dist(d)
    u = _interval_upper(d, x)
    z = zero(_partype(dist))
    (u === nothing || u <= minimum(dist)) && return z
    u >= maximum(dist) && return z + log1p(-_total_mass(dist))
    return _logccdf_ad_safe(dist, u)
end

#### Sampling

@doc "

Generate a random sample by discretising a sample from the underlying
distribution.

See also: [`quantile`](@ref)
"
function Base.rand(rng::AbstractRNG, d::IntervalCensored)
    return _censor_value(d, rand(rng, get_dist(d)))
end

# A batch of draws. A defective underlying law draws `missing` when the event
# never occurs, so the element type follows the single draw's: `Float64` for a
# proper law, `Union{Missing, Float64}` for a defective one.
function Base.rand(rng::AbstractRNG, d::IntervalCensored, n::Int)
    return _rand_batch(rng, d, n)
end

# The event never occurs, so it falls in no interval.
_censor_value(::IntervalCensored, ::Missing) = missing

# Map a continuous value onto the censored support: the start of the regular
# interval containing it, or the lower boundary of the arbitrary interval
# containing it (the nearest end boundary when it falls outside them all).
function _censor_value(d::IntervalCensored, x::Real)
    is_regular_intervals(d) && return _floor_to_interval(x, interval_width(d))
    return _find_interval_boundary(x, d.boundaries)
end

#### Quantile function

@doc "

Compute the quantile by inverting the step CDF.

The continuous quantile of the underlying distribution is mapped onto the
interval structure in the same way as `rand`, so quantiles and random draws
agree in distribution:
- For regular intervals: the start of the interval containing the continuous
  quantile, a multiple of the interval width.
- For arbitrary intervals: the lower boundary of the interval containing it.

`p = 0` and `p = 1` return `minimum(d)` and `maximum(d)`.

See also: [`cdf`](@ref)
"
function quantile(d::IntervalCensored, p::Real)
    0 <= p <= 1 ||
        throw(ArgumentError("quantile requires p in [0, 1]; got $(p)"))
    p == 0 && return minimum(d)
    p == 1 && return maximum(d)
    # Invert the step CDF: the continuous quantile mapped onto its interval
    # exactly as `rand` maps a draw, so quantiles and draws agree in law.
    return _censor_value(d, _initial_quantile(get_dist(d), p))
end

# Sampler method for efficient sampling
sampler(d::IntervalCensored) = d

# The total mass of the interval-censored law is the underlying law's: one, or
# the occurrence probability of a defective law.
function ConvolvedDistributions.occurrence_probability(d::IntervalCensored)
    return ConvolvedDistributions.occurrence_probability(get_dist(d))
end
