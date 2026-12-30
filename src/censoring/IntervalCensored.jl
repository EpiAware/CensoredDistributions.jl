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
        _check_first_boundary(dist, first(boundaries))

        # Own the boundaries: a caller's constant array stored next to an
        # active `dist` breaks strict Enzyme activity analysis.
        return new{D, typeof(boundaries)}(dist, copy(boundaries))
    end

    # A law already checked, with its numbers replaced.
    global _rebuilt(dist::D, boundaries::T) where {D, T} =
        new{D, T}(dist, boundaries)
end

# Mass below the first boundary is in no interval. Derivatives are left out, as
# ForwardDiff orders equal numbers by them.
function _check_first_boundary(dist, first_boundary)
    primal(minimum(dist)) < primal(first_boundary) && throw(
        ArgumentError(
            "the distribution can give values below the first interval " *
                "boundary. To record them at `-Inf`, use the boundaries " *
                "`[-Inf; boundaries]`. If the data cannot hold them, use " *
                "`truncated(dist; lower = first(boundaries))`. For one value " *
                "known to lie between `a` and `b`, score " *
                "`ConvolvedDistributions.logmass(dist, a, b)`"
        )
    )
    return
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

julia> weekly = interval_censored(Poisson(9), 7);  # daily counts, by week

julia> round(pdf(weekly, 7); digits = 4)  # a count of 7 to 13
0.7194
```

To differentiate a truncated count in its parameters, truncate it with
`truncated_ad_safe`, since the counts from `truncated` do not work with every
backend:

```julia
using EpiAwareADTools: truncated_ad_safe

rate -> logpdf(
    interval_censored(truncated_ad_safe(Poisson(rate); upper = 24), 7), 7
)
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

The boundaries must start at or below the smallest value `dist` can give.
Values at or above the last boundary are recorded at the last boundary, so its
own probability is the chance of being past it. With `[0, 2, 5, 10]` the masses
sit on 0, 2, 5 and 10 and sum to one (to the occurrence probability for a
defective law), and `pdf`, `cdf`, `rand` and `quantile` all use this convention.

# Arguments
- `dist`: The underlying distribution. A discrete one, such as a `Poisson`, is
  grouped into the intervals.
- `boundaries`: Vector of interval boundaries (must be sorted and strictly
  increasing, minimum length 2, and start at or below `minimum(dist)`)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> age_groups = [0, 18, 65, 100];

julia> age = truncated(Normal(40, 20); lower = 0);

julia> age_dist = interval_censored(age, age_groups);

julia> quantile(age_dist, 0.75)  # 75th percentile, a boundary value
18

julia> pdf(age_dist, 100) ≈ ccdf(age, 100)  # 100 or older
true
```

A law with no lower end needs a choice about values below the first boundary.
Start at `-Inf` to record them there, or truncate if the data cannot hold them:

```jldoctest
julia> using CensoredDistributions, Distributions

julia> serial_interval = Normal(3, 4);

julia> recorded = interval_censored(serial_interval, [-Inf; -5:20]);

julia> pdf(recorded, -Inf) ≈ cdf(serial_interval, -5)  # below -5
true

julia> kept = truncated(serial_interval; lower = -5);

julia> minimum(interval_censored(kept, -5:20))
-5
```

One person whose value is known to lie between two times needs no intervals.
Score the probability of that window:

```jldoctest
julia> using Distributions

julia> using ConvolvedDistributions: logmass

julia> delay = Gamma(2.0, 1.5);

julia> logmass(delay, 3, 5) ≈ log(cdf(delay, 5) - cdf(delay, 3))
true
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

The values that an interval-censored law can record: the starts of its
intervals.

With boundaries these are the boundaries themselves, as the mass at or above the
last one sits on it. With a width they are its multiples, and a law with no
upper or lower end gives an error, as its values cannot be listed.

# Examples
```jldoctest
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
"""
function Distributions.support(
        d::IntervalCensored{D, <:AbstractVector}
    ) where {D}
    return d.boundaries
end
Distributions.support(d::IntervalCensored{D, <:Real}) where {D} =
    _recorded_between(d.boundaries, minimum(d), maximum(d))
Distributions.support(
    d::Truncated{<:IntervalCensored{D, <:Real}}
) where {D} =
    _recorded_between(d.untruncated.boundaries, minimum(d), maximum(d))
function Distributions.support(
        d::Truncated{<:IntervalCensored{D, <:AbstractVector}}
    ) where {D}
    return filter(x -> minimum(d) <= x <= maximum(d), d.untruncated.boundaries)
end
function _recorded_between(width::Real, lowest, highest)
    isfinite(lowest) && isfinite(highest) || throw(
        ArgumentError(
            "the values of a law with no upper or lower end cannot be " *
                "listed. Give the ones to use, such as `0:20`, or give the " *
                "law bounds"
        )
    )
    start = _first_recorded(width, lowest)
    stop = _floor_to_interval(highest, width)
    width isa Integer && return Int(start):Int(width):Int(stop)
    return start:width:stop
end

# `pdf` gives the mass of the interval holding `x`, even if `x` does not start
# it. Distributions reads that as the mass on `x` alone at a bound, so they are
# dealt with here. A lower one moves up to the first value recorded.
function truncated(d::IntervalCensored, l::Real, u::Nothing)
    return invoke(
        truncated, Tuple{UnivariateDistribution, Real, Nothing}, d,
        _first_kept(d.boundaries, l, u), u
    )
end
function truncated(d::IntervalCensored, l::T, u::T) where {T <: Real}
    bounds = promote(_first_kept(d.boundaries, l, u), u)
    return invoke(
        truncated, Tuple{UnivariateDistribution, typeof.(bounds)...}, d,
        bounds...
    )
end
function EpiAwareADTools.truncated_ad_safe(
        d::IntervalCensored, l::Real, u::Union{Real, Nothing}
    )
    return invoke(
        EpiAwareADTools.truncated_ad_safe,
        Tuple{
            UnivariateDistribution, Union{Real, Nothing}, Union{Real, Nothing},
        }, d, _first_kept(d.boundaries, l, u), u
    )
end
# The first value recorded from `l` to `u`. With none there would be no mass to
# keep, and `rand` would draw for ever.
function _first_kept(boundaries, l, u)
    u === nothing || primal(l) <= primal(u) || throw(
        ArgumentError(
            "the lower bound must not be above the upper bound, got $l and $u"
        )
    )
    y = _first_recorded(boundaries, l)
    y === nothing && _throw_none_recorded("at or above $l")
    u === nothing && return y
    primal(y) <= primal(u) || y ≈ u || _throw_none_recorded("from $l to $u")
    return min(y, u)
end
_throw_none_recorded(range) = throw(
    ArgumentError(
        "the law records no value $range, so truncating it there keeps nothing"
    )
)
# The first value recorded at or above `x`, or `nothing`.
function _first_recorded(width::Real, x)
    isfinite(x) || return x
    y = -_interval_number(-x, width) * width
    # A value written as 0.3 is not lost to 3 * 0.1, which is a little more.
    return y ≈ x ? min(x, y) : y
end
function _first_recorded(boundaries::AbstractVector, x)
    i = searchsortedfirst(boundaries, x; by = primal)
    return i <= length(boundaries) ? boundaries[i] : nothing
end

# An upper bound stays where it is, as `pdf` answers for any value in the last
# interval kept, but a quantile is a value recorded.
function quantile(d::Truncated{<:IntervalCensored}, p::Real)
    x = quantile(d.untruncated, d.lcdf + p * d.tp)
    highest = _floor_observed(d.untruncated.boundaries, maximum(d))
    return clamp(x, minimum(d), highest)
end

# The mass on an upper bound is that recorded at it or later, which is right
# only for a bound that is itself recorded.
function censored(d::IntervalCensored, l::Nothing, u::Real)
    _check_recorded(d.boundaries, u)
    return invoke(
        censored, Tuple{UnivariateDistribution, Nothing, Real}, d, l, u
    )
end
function censored(d::IntervalCensored, l::T, u::T) where {T <: Real}
    _check_recorded(d.boundaries, u)
    return invoke(censored, Tuple{UnivariateDistribution, T, T}, d, l, u)
end
function _check_recorded(boundaries, u)
    lower, upper = _mass_bounds(boundaries, u)
    (isinf(u) || lower ≈ u) && return nothing
    instead = isnan(lower) ? "$(first(boundaries))" :
        isfinite(upper) ? "$lower or $upper" : "$lower"
    throw(
        ArgumentError(
            "the upper bound of `censored` must be a value that the law " *
                "records, which is the start of an interval. Use $instead in " *
                "place of $u"
        )
    )
end

# The number of the interval holding `x`. A decimal width such as 0.1 divides
# its own multiples inexactly, so a ratio within rounding of a whole number is
# that number.
function _interval_number(x::Real, interval::Real)
    ratio = x / interval
    nearest = round(ratio)
    close = abs(ratio - nearest) <= 4 * eps(float(one(ratio))) * abs(nearest)
    return close ? nearest : floor(ratio)
end

# Floor value to interval
function _floor_to_interval(x::Real, interval::Real)
    return _interval_number(x, interval) * interval
end

# The interval holding `x`: zero before the first boundary, and the number of
# boundaries at or after the last. ForwardDiff orders equal numbers by their
# derivatives, which would move a value off a fitted boundary it is on, so
# derivatives are left out.
function _find_interval_index(x::Real, intervals::AbstractVector)
    return searchsortedlast(intervals, x; by = primal)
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
    n = _interval_number(x, width)
    return (n * width, (n + 1) * width)
end

# The range of the underlying law whose mass is recorded at `x`'s interval
# start. With arbitrary boundaries the mass at or above the last one sits on it,
# matching where `rand` puts draws past it.
function _get_interval_bounds(d::IntervalCensored, x::Real)
    lower, upper = _mass_bounds(d.boundaries, x)
    return _below(d.dist, lower), _below(d.dist, upper)
end

# The point at which the inner CDF gives the mass strictly below `b`. That is
# `b` for a continuous law. A discrete law can have mass on `b`, so it is a
# little further down, by more than `_interval_number` treats as rounding, with
# a floor on the step so it is not lost at zero.
function _below(dist, b)
    (_is_discrete(dist) && isfinite(b)) || return b
    return b - 16 * eps(max(abs(float(b)), one(float(b))))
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
    idx >= length(boundaries) && return (T(boundaries[end]), T(Inf))
    return (T(boundaries[idx]), T(boundaries[idx + 1]))
end

# Distribution interface methods
function params(d::IntervalCensored)
    return (_params(get_dist(d))..., d.boundaries)
end

Base.eltype(::Type{<:IntervalCensored{D, T}}) where {D, T} = _dist_eltype(D)
# A mixture has no `eltype` of its own, and Distributions.jl reads that of any
# discrete law as `Int`, which cannot hold a half day or a very long delay.
function Base.eltype(
        ::Type{<:UnivariateMixture{Discrete, D}}
    ) where {
        D <: Union{
            IntervalCensored, Truncated{<:IntervalCensored},
            Distributions.Censored{<:IntervalCensored},
        },
    }
    return isconcretetype(D) ? eltype(D) : Float64
end
# A whole-number width puts every value on a whole number, so
# ConvolvedDistributions can add such laws exactly. It reads this from a whole
# number `eltype`, which these laws do not have for the reason above.
const _WholeNumbers = IntervalCensored{<:Any, <:Integer}
ConvolvedDistributions.support_kind(::Type{<:_WholeNumbers}) = Discrete
function ConvolvedDistributions.support_kind(
        ::Type{
            <:UnivariateMixture{
                Discrete, <:Union{_WholeNumbers, Truncated{<:_WholeNumbers}},
            },
        }
    )
    return Discrete
end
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
        return d.boundaries[_find_interval_index(cont_min, d.boundaries)]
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
        return d.boundaries[idx]
    end
end

function insupport(d::IntervalCensored, x::Real)
    # Each interval's mass sits on its start, so `x` is in the support when the
    # interval containing it overlaps the inner support. Testing the inner
    # support at `x` itself would drop a first interval that the inner support
    # starts inside (e.g. a shifted delay on [0.5, Inf) censored to [0, 1)).
    lower, upper = _get_interval_bounds(d, x)
    (isnan(lower) || isnan(upper)) && return false
    return _meets_support(get_dist(d), lower, upper)
end
function _meets_support(dist, lower, upper)
    lo, hi = _support_ends(dist)
    return upper > lo && lower <= hi
end
# The ends of the support to compare with, which carry no derivative. Going
# back through the end `s * Inf` of a scaled law would give `NaN`, so this is
# marked as constant for Mooncake and Enzyme.
function _support_ends(dist)
    # One type for both ends: a count law starts at an integer and has no top,
    # and Enzyme cannot type a tuple that mixes the two.
    return promote(float(primal(minimum(dist))), float(primal(maximum(dist))))
end

#### Probability functions

@doc "

Compute the probability mass for the interval containing `x`.

See also: [`logpdf`](@ref), [`cdf`](@ref)
"
function pdf(d::IntervalCensored, x::Real)
    return exp(logpdf(d, x))
end

# A difference of CDFs is right to about 1e-12. One smaller than this may have
# fewer than eight digits, so its log, or its share of as little mass, is taken
# from log tail probabilities instead.
const _SMALL_MASS = 1.0e-4

# The log of the mass above `lower` and up to `upper` as a share of what the law
# keeps. There is no branch on a fitted number, which a ReverseDiff tape would
# keep. No interval holds more than the law keeps, so the score is `-Inf` for a
# law that keeps nothing. The limit on the divisor stops that from being `NaN`.
_log_share_between(dist, lower, upper) = logmass(dist, lower, upper)
function _log_share_between(dist::Truncated, lower, upper)
    held = logmass(dist.untruncated, _within(dist, lower, upper)...)
    kept = dist.logtp
    return min(held, kept) - max(kept, -floatmax(primal(kept)))
end
_share_between(dist, lower, upper) = exp(_log_share_between(dist, lower, upper))
# The part of an interval that a truncation keeps.
function _within(dist, lower, upper)
    a = dist.lower === nothing ? lower :
        max(lower, _below(dist.untruncated, dist.lower))
    b = dist.upper === nothing ? upper : min(upper, dist.upper)
    return a, b
end

# The same shares, from the CDF of `_mass_law(dist)` at both ends.
function _share_from_cdfs(dist, lower, upper, below, above)
    kept = _kept_mass(dist)
    _keeps_little(dist) && return _share_between(dist, lower, upper)
    share = (above - below) / kept
    return clamp(share, zero(share), one(share))
end
function _log_share_from_cdfs(dist, lower, upper, below, above)
    held = above - below
    held < _SMALL_MASS && return _log_share_between(dist, lower, upper)
    return log(held / _kept_mass(dist))
end

# An interval's mass is a difference of the CDF of `_mass_law(dist)`, divided
# by `_kept_mass(dist)`. For a truncated law that is the untruncated one.
_mass_law(dist) = dist
_mass_law(dist::Truncated) = dist.untruncated
_kept_mass(dist) = one(_partype(dist))
_kept_mass(dist::Truncated) = dist.tp
# Known from the type for other laws, as a traced number cannot be compared.
_keeps_little(dist) = false
_keeps_little(dist::Truncated) = dist.tp < _SMALL_MASS

# The CDF of that law at the lower and upper edges of the support, outside
# which there is no mass.
_bottom_cdf(dist) = zero(_partype(dist))
_bottom_cdf(dist::Truncated) =
    dist.lower === nothing ? zero(dist.tp) : dist.lcdf
_top_cdf(dist) = zero(_partype(dist)) + _total_mass(dist)
_top_cdf(dist::Truncated) = dist.upper === nothing ?
    zero(dist.tp) + _total_mass(dist.untruncated) : dist.ucdf

@doc "

Compute the log probability mass for the interval containing `x`.

See also: [`pdf`](@ref), [`logcdf`](@ref)
"
function logpdf(d::IntervalCensored, x::Real)
    # A fitted end can put the value in another interval at each replay.
    _on_tape(d.boundaries, x) &&
        return forward_differentiated(_logpdf_at, d, x)
    return _logpdf_at(d, x)
end
function _logpdf_at(d, x::Real)
    lower, upper = _get_interval_bounds(d, x)
    # There is no such interval.
    (isnan(lower) || isnan(upper)) && return float(_partype(d))(-Inf)
    return _log_share_between(get_dist(d), lower, upper)
end

# Whether a truncation keeps none of the law's mass. A `NaN` mass is not none,
# so that a failed calculation shows. ForwardDiff does not find an infinite
# number with a derivative equal to `-Inf`, so derivatives are left out.
_massless(dist::Truncated) = primal(dist.logtp) == -Inf

# The log CDF and log survival at a point inside the support. For a truncated
# law they come from the untruncated one, as its masses do.
_log_mass_below(dist, u) = logcdf_ad_safe(dist, u)
function _log_mass_below(dist::Truncated, u)
    law = dist.untruncated
    dist.lower === nothing && return logcdf_ad_safe(law, u) - dist.logtp
    return logmass(law, _below(law, dist.lower), u) - dist.logtp
end
_log_mass_above(dist, u) = logccdf_ad_safe(dist, u)
function _log_mass_above(dist::Truncated, u)
    law = dist.untruncated
    dist.upper === nothing && return logccdf_ad_safe(law, u) - dist.logtp
    return logmass(law, u, dist.upper) - dist.logtp
end

#### Scoring a vector of values

# Values of mixed number types converted to the one they promote to.
_one_type(x) = convert(Vector{mapreduce(typeof, promote_type, x)}, x)

# The positions that put `values` in order with no repeats, and the place each
# value then has. The values may depend on fitted parameters but their order
# does not vary with them, so this is marked as constant for Mooncake and
# Enzyme, which cannot differentiate the sort.
function _sorted_unique_positions(values)
    positions = sortperm(values)
    places = similar(positions)
    n = 0
    for i in positions
        if n == 0 || values[i] != values[positions[n]]
            n += 1
            positions[n] = i
        end
        places[i] = n
    end
    return resize!(positions, n), places
end

@doc """
    _cdf_at_ends(d::IntervalCensored, ends)

The CDF of `_mass_law(get_dist(d))` at each of `ends`, to be read with
`_cdf_at(cdfs, i)`.

The CDF is evaluated once for each distinct end inside the support, as
primarycensored's `dprimarycensored` evaluates it once on a grid
(https://primarycensored.epinowcast.org/reference/dprimarycensored.html).
They go in one call to `_batched_cdf`, which for a uniform primary event shares
the delay CDF between adjacent windows, following Jessica Cox's WrenOpt in
JuliaBayes/Wren.jl.

An end at or past an edge of the support has the value of the edge. It is not
evaluated, as its gradient can be `NaN`. The values are read where they are
rather than copied out for each end, as Enzyme differentiates every copy.
"""
function _cdf_at_ends(d::IntervalCensored, ends::AbstractVector)
    dist = get_dist(d)
    positions, places = _sorted_unique_positions(ends)
    first_in, last_in = _positions_inside(
        ends, positions, _support_ends(dist)...
    )
    bottom, top = _bottom_cdf(dist), _top_cdf(dist)
    values = first_in > last_in ? typeof(top)[] :
        _batched_cdf(_mass_law(dist), ends[positions[first_in:last_in]])
    return (; values, places, before = first_in - 1, bottom, top)
end
function _cdf_at(cdfs, i)
    k = cdfs.places[i] - cdfs.before
    k < 1 && return cdfs.bottom
    k > length(cdfs.values) && return cdfs.top
    return cdfs.values[k]
end
_cdf_type(cdfs) = promote_type(typeof(cdfs.top), eltype(cdfs.values))

# The first and last places in `order`, which sorts `values`, that hold a value
# strictly inside `(lo, hi)`. Enzyme rejects `searchsorted` here, which compares
# floats by their bits.
function _positions_inside(values, order, lo, hi)
    value(i) = primal(values[order[i]])
    first_in, last_in = 1, length(order)
    while first_in <= last_in && value(first_in) <= lo
        first_in += 1
    end
    while last_in >= first_in && value(last_in) >= hi
        last_in -= 1
    end
    return first_in, last_in
end

@doc """
    _batched_cdf(dist, xs)

The CDF of `dist` at each of the sorted, non-empty interior boundaries `xs`.
A primary-censored law is evaluated in one batched call, which can share work
between the points.
"""
function _batched_cdf(dist, xs::AbstractVector)
    v1 = cdf_ad_safe(dist, xs[1])
    out = Vector{typeof(v1)}(undef, length(xs))
    out[1] = v1
    for i in 2:length(xs)
        out[i] = cdf_ad_safe(dist, xs[i])
    end
    return out
end
_batched_cdf(dist::PrimaryCensored, xs::AbstractVector) =
    cdf(_convolved(dist), xs)

@doc """
    _each_share(share, outside, d, x)

The mass of the interval containing each `x` as `share` of the mass kept, which
is `_share_from_cdfs` or `_log_share_from_cdfs`, and `outside` where there is no
such interval. The CDF is evaluated once per unique interval end.
"""
function _each_share(
        share::F, outside, d::IntervalCensored, x::AbstractVector{<:Real}
    ) where {F}
    dist = get_dist(d)
    n = length(x)
    # The lower ends and then the upper ones, both `-Inf` for no interval.
    ends = Vector{float(promote_type(eltype(x), eltype(d.boundaries)))}(
        undef, 2n
    )
    for (i, xi) in enumerate(x)
        lower, upper = _get_interval_bounds(d, xi)
        none = isnan(lower) || isnan(upper)
        ends[i] = none ? oftype(lower, -Inf) : lower
        ends[n + i] = none ? oftype(upper, -Inf) : upper
    end
    cdfs = _cdf_at_ends(d, ends)
    T = promote_type(
        eltype(x), eltype(d), _cdf_type(cdfs), typeof(_kept_mass(dist))
    )
    out = Vector{T}(undef, n)
    for i in 1:n
        lower, upper = ends[i], ends[n + i]
        out[i] = _meets_support(dist, lower, upper) ?
            share(dist, lower, upper, _cdf_at(cdfs, i), _cdf_at(cdfs, n + i)) :
            outside
    end
    return out
end

@doc "

Compute probability masses for an array of values using optimised vectorisation.

This method collects the unique interval boundaries, evaluates the CDF once at
each and differences the cached values, as primarycensored's
`dprimarycensored` does on a grid. For a uniform primary event the delay CDF
is also shared between adjacent windows, following Jessica Cox's WrenOpt
in JuliaBayes/Wren.jl.

A mass far in a tail is right to about 1e-12 rather than to a number of digits.
[`logpdf`](@ref) keeps its digits there, so use it for a likelihood.

See also: [`pdf`](@ref), [`logpdf`](@ref)
"
function pdf(d::IntervalCensored, x::AbstractVector{<:Real})
    isconcretetype(eltype(x)) || isempty(x) || return pdf(d, _one_type(x))
    return _score(_pdf_at_each, d, x)
end
_pdf_at_each(d, x) = _each_share(_share_from_cdfs, 0, d, x)

@doc "

Compute log probability masses for an array of values, as [`pdf`](@ref) does
for the masses.

See also: [`pdf`](@ref), [`logpdf`](@ref)
"
function logpdf(d::IntervalCensored, x::AbstractVector{<:Real})
    isconcretetype(eltype(x)) || isempty(x) || return logpdf(d, _one_type(x))
    return _score(_logpdf_at_each, d, x)
end
_logpdf_at_each(d, x) = _each_share(_log_share_from_cdfs, -Inf, d, x)

# Where the inner CDF gives the mass up to the end of the interval containing
# `x`, or `nothing` below the first boundary.
# The interval-censored law puts each interval's mass on its start, so its CDF
# at `x` is the inner CDF at the end of the interval containing `x`.
function _interval_upper(d::IntervalCensored, x::Real)
    if is_regular_intervals(d)
        w = interval_width(d)
        return _below(d.dist, last(_interval_bounds(w, x)))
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

_cdf_at_value(d, x) = _interval_cdf(d, x, cdf)
_logcdf_at_value(d, x) = _interval_cdf(d, x, logcdf)
function _interval_cdf(d::IntervalCensored, x::Real, f::Function)
    T = float(_partype(d))
    below = T(f === logcdf ? -Inf : 0)
    dist = get_dist(d)
    u = _interval_upper(d, x)
    u === nothing && return below
    lo, hi = _support_ends(dist)
    u <= lo && return below
    # At or past the top of the support the CDF is the inner law's total
    # mass: one, or the occurrence probability of a defective law.
    if u >= hi
        total = _total_mass(dist)
        return zero(T) + (f === logcdf ? log(total) : total)
    end
    # The AD-safe helpers keep the `Gamma` path differentiable rather than
    # hitting `gamma_inc` directly.
    f === logcdf && return _log_mass_below(dist, u)
    return _share_between(dist, oftype(float(u), -Inf), u)
end

@doc "

Compute the cumulative distribution function, `P(Y <= x)`.

Each interval's mass sits on its start, so the CDF at `x` is the underlying
CDF at the end of the interval containing `x`. It agrees with the sum of
[`pdf`](@ref) over the interval starts up to `x`.

See also: [`logcdf`](@ref)
"
function cdf(d::IntervalCensored, x::Real)
    return _score(_cdf_at_value, d, x)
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
    isconcretetype(eltype(x)) || isempty(x) || return cdf(d, _one_type(x))
    return _score(_cdf_at_values, d, x)
end
function _cdf_at_values(d, x)
    dist = get_dist(d)
    # The end of the interval containing each value, or `-Inf` below the first
    # boundary.
    ends = Vector{float(promote_type(eltype(x), eltype(d.boundaries)))}(
        undef, length(x)
    )
    for (i, xi) in enumerate(x)
        u = _interval_upper(d, xi)
        ends[i] = u === nothing ? oftype(ends[i], -Inf) : u
    end
    cdfs = _cdf_at_ends(d, ends)
    T = promote_type(eltype(ends), _cdf_type(cdfs), typeof(_kept_mass(dist)))
    out = Vector{T}(undef, length(x))
    lo, hi = _support_ends(dist)
    for i in eachindex(ends)
        u = ends[i]
        out[i] = if u <= lo
            zero(T)
        elseif u >= hi
            zero(T) + _total_mass(dist)
        else
            _share_from_cdfs(
                dist, oftype(u, -Inf), u, cdfs.bottom, _cdf_at(cdfs, i)
            )
        end
    end
    return out
end

@doc "

Compute the log cumulative distribution function.

See also: [`cdf`](@ref)
"
function logcdf(d::IntervalCensored, x::Real)
    return _score(_logcdf_at_value, d, x)
end

# The survival functions read the underlying law's log survival, since
# `1 - cdf` rounds to zero in the upper tail, where a record right-censored
# late in follow-up lies.
ccdf(d::IntervalCensored, x::Real) = exp(logccdf(d, x))

function logccdf(d::IntervalCensored, x::Real)
    return _score(_logccdf_at_value, d, x)
end
function _logccdf_at_value(d, x)
    dist = get_dist(d)
    u = _interval_upper(d, x)
    z = zero(_partype(dist))
    u === nothing && return z
    lo, hi = _support_ends(dist)
    u <= lo && return z
    u >= hi && return z + log1p(-_total_mass(dist))
    return _log_mass_above(dist, u)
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
    return _censor_value(d, _quantile(get_dist(d), p))
end

# Sampler method for efficient sampling
sampler(d::IntervalCensored) = d

#### Moments

@doc "

The mean of the values recorded, which are the starts of the intervals.

It is a sum over the intervals. A law with no upper or lower end is summed until
what is left is about 1e-7 of the result, judged from how fast the last parts
fall. A law that needs more than 262,144 intervals for that, such as one with an
infinite mean, gives an error.

See also: [`var`](@ref)
"
mean(d::IntervalCensored) = _score(_interval_mean, d)
function _interval_mean(d)
    values = _recorded_values(d, 1)
    return sum(values .* pdf(d, values))
end

@doc "

The variance of the values recorded, summed as for [`mean`](@ref).

See also: [`mean`](@ref)
"
var(d::IntervalCensored) = _score(_interval_var, d)
_interval_var(d) = _central_moment(d, 2)
function _central_moment(d, order)
    values = _recorded_values(d, order)
    masses = pdf(d, values)
    centre = sum(values .* masses)
    return sum((values .- centre) .^ order .* masses)
end

@doc "

The skewness of the values recorded, summed as for [`mean`](@ref).

See also: [`var`](@ref), [`kurtosis`](@ref)
"
skewness(d::IntervalCensored) = _score(_interval_skewness, d)
function _interval_skewness(d)
    spread = _central_moment(d, 2)
    return _central_moment(d, 3) / (spread * sqrt(spread))
end

@doc "

The excess kurtosis of the values recorded, which is zero for a `Normal`, summed
as for [`mean`](@ref).

See also: [`var`](@ref), [`skewness`](@ref)
"
kurtosis(d::IntervalCensored) = _score(_interval_kurtosis, d)
_interval_kurtosis(d) = _central_moment(d, 4) / _central_moment(d, 2)^2 - 3

# Not from the skewness and kurtosis, which do not exist where every value falls
# in one interval.
function cumulants(d::IntervalCensored)
    return mean(d), var(d), _score(_interval_third, d),
        _score(_interval_fourth, d)
end
_interval_third(d) = _central_moment(d, 3)
_interval_fourth(d) = _central_moment(d, 4) - 3 * _central_moment(d, 2)^2

# The values that a sum for the moment of this `order` runs over.
_recorded_values(d::IntervalCensored, order) = d.boundaries
function _recorded_values(d::IntervalCensored{D, <:Real}, order) where {D}
    numbers = _summed_intervals(map_params(primal, d), order)
    # Not a range, as Enzyme gives a range times a number the wrong gradient.
    return [number * interval_width(d) for number in numbers]
end

const _MOST_INTERVALS = 2^18
# Largest share of a moment left out, and of the law's mass.
const _MOMENT_REST = 1.0e-7
const _MASS_REST = 1.0e-8

# Which intervals to sum over, numbered from zero. This does not vary with the
# parameters, and is marked as constant for Mooncake and Enzyme.
function _summed_intervals(d, order)
    width = interval_width(d)
    number(x) = round(Int, x / width)
    middle = number(quantile(d, 0.5))
    function last_one(step, stop)
        most = isfinite(stop) ? abs(number(stop) - middle) : typemax(Int)
        reach, size, sofar, before, fell = 0, 32, 0.0, Inf, 0.0
        while reach < min(most, _MOST_INTERVALS)
            offsets = (reach + 1):(reach + size)
            values = (middle .+ step .* offsets) .* width
            part = sum((offsets .* width) .^ order .* pdf(d, values))
            reach, size, sofar = reach + size, 2 * size, sofar + part
            edge = values[end]
            beyond = step > 0 ? ccdf(d, edge) : cdf(d, edge)
            # Each part covers twice the range of the last, so the parts of a
            # power law fall by a steady factor.
            fall = part == 0 ? 0.0 : part / before
            scale = order == 1 ? sofar + abs(middle * width) : sofar
            enough = _MOMENT_REST * scale
            rest = fall < 1 ? part * fall / (1 - fall) : Inf
            # No less than what lies beyond, at the nearest it can be.
            rest = max(rest, beyond * (reach * width)^order)
            beyond <= _MASS_REST && rest <= enough &&
                return middle + step * min(reach, most)
            more = fall < 1 ? log(enough / rest) / log(fall) : Inf
            steady = 0.95 * fell < fall < 1.05 * fell
            steady && beyond < 0.01 && most > _MOST_INTERVALS &&
                log2(reach) + more > log2(_MOST_INTERVALS) && break
            before, fell = part, fall
        end
        reach >= most && return middle + step * most
        throw(
            ArgumentError(
                "the tail is too heavy to sum this moment over " *
                    "$_MOST_INTERVALS intervals; truncate the law, for " *
                    "example with `upper`, or use wider intervals"
            )
        )
    end
    return last_one(-1, minimum(d)):last_one(1, maximum(d))
end

# The total mass of the interval-censored law is the underlying law's: one, or
# the occurrence probability of a defective law.
function ConvolvedDistributions.occurrence_probability(d::IntervalCensored)
    return ConvolvedDistributions.occurrence_probability(get_dist(d))
end
