# The law of the observed time given the primary event time, for an
# interval-censored or truncated pipeline over a primary-censored law.

# Unwrap censoring, truncation, and `Latent` wrappers down to the underlying
# `PrimaryCensored` node without stripping wrappers *inside* `PrimaryCensored`.
# Accumulates nested truncation bounds and cached `logtp` directly from any
# `Truncated` layer so `_SecondaryConditional` avoids redundant marginal CDF
# evaluation.
function _unwrap_primary_censored(d::PrimaryCensored)
    return (
        delay = d.dist, primary_event = d.primary_event,
        lower = -Inf, upper = Inf, interval = nothing, logZ = nothing,
    )
end
_unwrap_primary_censored(d::Latent) = _unwrap_primary_censored(d.dist)
function _unwrap_primary_censored(d::IntervalCensored)
    inner = _unwrap_primary_censored(d.dist)
    isnothing(inner.interval) || _throw_unsupported_conditional(d)
    return (; inner..., interval = d.boundaries)
end
function _unwrap_primary_censored(d::Truncated)
    inner = _unwrap_primary_censored(d.untruncated)
    # Truncating the recorded interval start is not truncating the total time.
    isnothing(inner.interval) || throw(
        ArgumentError(
            "the latent form needs truncation inside interval censoring, as " *
                "double_interval_censored builds it"
        )
    )
    lo = max(something(d.lower, -Inf), inner.lower)
    hi = min(something(d.upper, Inf), inner.upper)
    lo, hi = promote(lo, hi)
    lz = isnothing(inner.logZ) ? d.logtp : inner.logZ + d.logtp
    return (; inner..., lower = lo, upper = hi, logZ = lz)
end
_unwrap_primary_censored(d) = _throw_unsupported_conditional(d)

# Unwrap a `Latent` to its wrapped distribution before selecting the
# conditional.
_conditional(d::Latent, p) = _conditional(d.dist, p)

# An interval-censored or truncated pipeline keeps both on the total
# `p + delay`.
function _conditional(d::Union{IntervalCensored, Truncated}, p)
    meta = _unwrap_primary_censored(d)
    return _SecondaryConditional(
        meta.delay, meta.lower, meta.upper, meta.interval, p, meta.logZ
    )
end

@doc """
The distribution of the observed time under a `double_interval_censored`
pipeline given a realised primary `p`: the continuous total `p + delay`
truncated to `[lower, upper]` and interval-censored on the absolute grid. Scored
with `logpdf`/`rand` (no closed-form `cdf`/`quantile`) and scaled by the
pipeline truncation constant so the joint over `p` integrates to the analytic
`double_interval_censored` marginal. A `nothing` `interval` is the
truncated-only continuous case.

Fields `delay`, `lower`, `upper`, `interval`, `p`, `logZ`. Always carries a
truncation or an interval; the bare untruncated case is a `_ShiftedDelayCore`
instead.
"""
struct _SecondaryConditional{D, B, I, P <: Real, Z} <:
    UnivariateDistribution{Continuous}
    delay::D
    lower::B
    upper::B
    interval::I
    p::P
    logZ::Z
end
function Distributions.partype(d::_SecondaryConditional)
    return promote_type(_partype(d.delay), _struct_partype(typeof(d)))
end

# Whether the truncation keeps any of the law's mass. A `NaN` mass passes, so
# that the score is `NaN` too.
_has_mass(::Nothing) = true
_has_mass(logZ) = !(primal(logZ) == -Inf)

@inline _logZ_or_zero(logZ, ref) = isnothing(logZ) ? zero(ref) : logZ
@inline function _continuous_lower(delay, lower, p)
    return isfinite(minimum(delay)) ? max(lower, p + minimum(delay)) : lower
end
@inline function _continuous_upper(delay, upper, p)
    return isfinite(maximum(delay)) ? min(upper, p + maximum(delay)) : upper
end

function minimum(d::_SecondaryConditional)
    c_lo = _continuous_lower(d.delay, d.lower, d.p)
    return _interval_minimum(d.interval, c_lo)
end
_interval_minimum(::Nothing, c_lo) = c_lo
function _interval_minimum(width::Real, c_lo)
    return isinf(c_lo) ? float(c_lo) : _floor_to_interval(c_lo, width)
end
function _interval_minimum(boundaries::AbstractVector, c_lo)
    for i in 1:(length(boundaries) - 1)
        boundaries[i + 1] > c_lo && return boundaries[i]
    end
    return boundaries[end]
end

function maximum(d::_SecondaryConditional)
    # A discrete law can take its largest value.
    last_y = d.p + maximum(d.delay)
    _is_discrete(d.delay) && last_y < d.upper &&
        return _floor_observed(d.interval, last_y)
    c_hi = _continuous_upper(d.delay, d.upper, d.p)
    return _interval_maximum(d.interval, c_hi)
end
# The start of the last interval that starts below `c_hi`. One that starts at
# the top of a continuous law holds none of it.
_interval_maximum(::Nothing, c_hi) = c_hi
function _interval_maximum(width::Real, c_hi)
    isinf(c_hi) && return float(c_hi)
    return (-_interval_number(-c_hi, width) - 1) * width
end
function _interval_maximum(boundaries::AbstractVector, c_hi)
    for i in length(boundaries):-1:1
        primal(boundaries[i]) < primal(c_hi) && return boundaries[i]
    end
    return boundaries[1]
end

# With interval censoring, `y` is in the support when some delay is recorded
# there. The continuous case tests `y` itself against both truncation bounds and
# the shifted delay support.
function insupport(d::_SecondaryConditional, y::Real)
    return _secondary_insupport(d.interval, d, y)
end
function _secondary_insupport(interval, d::_SecondaryConditional, y::Real)
    lo, hi = _delay_range(d.delay, interval, d.lower, d.upper, d.p, y)
    return hi > lo
end
function _secondary_insupport(::Nothing, d::_SecondaryConditional, y::Real)
    return d.lower <= y <= d.upper && _insupport(d.delay, y - d.p)
end

function logpdf(d::_SecondaryConditional, y::Real)
    return _secondary_logpdf(d.interval, d, y)
end
pdf(d::_SecondaryConditional, y::Real) = exp(logpdf(d, y))

# This law has no closed-form CDF, quantile or mean, so asking for one says
# what to use instead. `logcdf` and `ccdf` fall through to `cdf`.
function cdf(d::_SecondaryConditional, ::Real)
    throw(
        ArgumentError(
            "cdf is undefined for an interval-censored / truncated " *
                "primary-conditional pipeline; score it with `logpdf` instead"
        )
    )
end
function quantile(d::_SecondaryConditional, ::Real)
    throw(
        ArgumentError(
            "quantile is undefined for an interval-censored / truncated " *
                "primary-conditional pipeline; sample it with `rand` instead"
        )
    )
end
function mean(d::_SecondaryConditional)
    throw(
        ArgumentError(
            "mean is undefined for an interval-censored / truncated " *
                "primary-conditional pipeline; estimate it from `rand` " *
                "draws instead"
        )
    )
end

# Interval-censored secondary: the mass of the total `p + delay` recorded at
# `y`, clamped to the truncation bounds and scaled by Z. The bounds and the mass
# are those of the marginal `IntervalCensored` law.
function _secondary_logpdf(interval, d::_SecondaryConditional, y::Real)
    lo, hi = _delay_range(d.delay, interval, d.lower, d.upper, d.p, y)
    hi > lo && _has_mass(d.logZ) || return oftype(float(y) - float(d.p), -Inf)
    log_mass = _log_share_between(d.delay, lo, hi)
    return log_mass - _logZ_or_zero(d.logZ, log_mass)
end

# The delays recorded at `y`, as the ends between which to take the mass of the
# delay. Both ends move just below a value that a discrete law can take, so that
# the first is counted and the last is not, and stay inside the support.
function _delay_range(delay, interval, lower, upper, p, y)
    first_y, last_y = _mass_bounds(interval, y)
    lo = _below(delay, _delay_until(max(first_y, lower), p))
    hi = _below(delay, _delay_until(min(last_y, upper), p))
    first_x, last_x = minimum(delay), maximum(delay)
    isfinite(first_x) && (lo = max(lo, _below(delay, first_x)))
    isfinite(last_x) && (hi = min(hi, last_x))
    return lo, hi
end

# The delay that puts the observed time at `x`. An infinite `x` is kept
# constant: with a derivative, ForwardDiff does not find it equal to the end of
# the support.
_delay_until(x, p) = isfinite(x) ? x - p : oftype(x - p, x)

# Continuous secondary (truncated but not interval-censored): the shifted delay
# density inside the truncation window, scaled by Z.
function _secondary_logpdf(::Nothing, d::_SecondaryConditional, y::Real)
    (d.lower <= y <= d.upper && _insupport(d.delay, y - d.p)) ||
        return oftype(float(y) - float(d.p), -Inf)
    lp = logpdf(d.delay, y - d.p)
    _has_mass(d.logZ) || return oftype(lp, -Inf)
    return lp - _logZ_or_zero(d.logZ, lp)
end

# Draw an observed time given `p`: the total `p + delay` restricted to the
# truncation bounds, then recorded at its interval (the continuous total when
# there is no interval). Inside a pipeline with intervals `upper` is strict, so
# every draw has a finite `logpdf`.
_in_secondary_support(interval, upper, lower, total) = lower <= total < upper
_in_secondary_support(::Nothing, upper, lower, total) = lower <= total <= upper

function Base.rand(rng::AbstractRNG, d::_SecondaryConditional)
    for _ in 1:10_000
        total = d.p + rand(rng, d.delay)
        _in_secondary_support(d.interval, d.upper, d.lower, total) || continue
        return _floor_observed(d.interval, total)
    end
    throw(
        ErrorException(
            "could not draw an in-bounds secondary delay after 10000 " *
                "tries; the truncation bounds may be inconsistent with the " *
                "delay support"
        )
    )
end
_floor_observed(width::Real, total) = _floor_to_interval(total, width)
function _floor_observed(boundaries::AbstractVector, total)
    return _find_interval_boundary(total, boundaries)
end
_floor_observed(::Nothing, total) = total

# --- Batched latent conditional -------------------------------------------
# Score a vector of observed times `ys` against a single latent distribution,
# each with its own primary in `ps`, and sum the per-record log densities in one
# vectorised pass (one AD tape) so a model can add a single
# `logpdf(PrimaryConditional(d, ps), ys)` term instead of a per-record loop.
# Dispatched on the wrapped distribution, mirroring `_conditional`. The public
# entry is `logpdf(PrimaryConditional(d, ps), ys)` in `latent_observations.jl`.

# Bare primary-censored distribution: the secondary is the continuous delay
# shifted by the primary, so the summed score is `sum(logpdf(delay, y - p))`.
function _latent_batched_logpdf(
        d::PrimaryCensored, ys::AbstractVector,
        ps::AbstractVector
    )
    return sum(logpdf.(Ref(d.dist), ys .- ps))
end

function _latent_batched_logpdf(
        d::Latent, ys::AbstractVector, ps::AbstractVector
    )
    return _latent_batched_logpdf(d.dist, ys, ps)
end

# Truncated but not interval-censored: one record at a time. An explicit loop
# rather than `sum` over a generator, whose closure would hold the constant `ys`
# next to the active `ps`, which strict Enzyme rejects.
function _latent_batched_logpdf(
        d::Truncated, ys::AbstractVector, ps::AbstractVector
    )
    return _sum_records(d, ys, ps)
end
function _sum_records(d, ys, ps)
    total = zero(promote_type(_partype(d), float(eltype(ps))))
    for i in eachindex(ys, ps)
        total += _score_given(d, ps[i], ys[i])
    end
    return total
end

# Interval-censored: one vectorised pass, or one node for each record on a tape.
function _latent_batched_logpdf(
        d::IntervalCensored, ys::AbstractVector, ps::AbstractVector
    )
    _on_tape(d, ps) && return _sum_records(d, ys, ps)
    (; delay, lower, upper, interval, logZ) = _unwrap_primary_censored(d)
    ends = _delay_range.(Ref(delay), Ref(interval), lower, upper, ps, ys)
    lo, hi = first.(ends), last.(ends)
    held = _delay_cdf.(Ref(delay), hi) .- _delay_cdf.(Ref(delay), lo)
    # A small mass, or none, needs the log route.
    all(>=(_SMALL_MASS), held) || return _sum_records(d, ys, ps)
    total = sum(log.(held))
    _has_mass(logZ) || return oftype(total, -Inf)
    return total - length(ys) * _logZ_or_zero(logZ, total)
end

# The CDF of the delay. An edge of the support is not evaluated, because its
# gradient can be `NaN`.
function _delay_cdf(delay, x)
    T = promote_type(typeof(float(x)), _partype(delay))
    x <= minimum(delay) && return zero(T)
    x >= maximum(delay) && return zero(T) + _total_mass(delay)
    return cdf_ad_safe(delay, x)
end
