# Interval-censored, truncated secondary conditional of a
# `double_interval_censored` pipeline given a sampled primary. Split from
# `PrimaryConditional.jl` to reference pipeline types and helpers included
# later.

# Unwrap censoring, truncation, and `Latent` wrappers down to the underlying
# `PrimaryCensored` node without stripping wrappers *inside* `PrimaryCensored`.
# Accumulates nested truncation bounds and cached `logtp` directly from any
# `Truncated` layer so `_SecondaryConditional` avoids redundant marginal CDF
# evaluation.
function _unwrap_primary_censored(d::PrimaryCensored)
    return (
        delay = d.dist, primary_event = d.primary_event,
        method = solver_method(d), lower = -Inf, upper = Inf,
        interval = nothing, logZ = nothing,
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
    lo,
        hi = promote(
        max(_bound_or(d.lower, -Inf), inner.lower),
        min(_bound_or(d.upper, Inf), inner.upper)
    )
    lz = isnothing(inner.logZ) ? d.logtp : inner.logZ + d.logtp
    return (; inner..., lower = lo, upper = hi, logZ = lz)
end
_unwrap_primary_censored(d) = _throw_unsupported_conditional(d)

# Unwrap a `Latent` to its wrapped distribution before selecting the
# conditional.
_conditional(d::Latent, p) = _conditional(d.dist, p)

# Dedicated per-wrapper methods, so the interval-censored and truncated-only
# pipelines each dispatch to their own handler with no `Union`. Both keep the
# AD-stable below-support handling downstream (the interval mass goes through
# `_delay_cdf`; see there for why stock `truncated` is not used).
# Interval-censored pipeline: the conditional scores the interval-censored,
# truncated mass of the total `p + delay`.
_conditional(d::IntervalCensored, p) = _secondary_conditional(d, p)
# Truncated-only pipeline: the conditional is the continuous shifted delay
# inside the truncation window (no interval spec).
_conditional(d::Truncated, p) = _secondary_conditional(d, p)
# Shared builder: read the delay, primary prior, solver method, truncation
# bounds, cached `logZ`, and interval spec off the pipeline and carry `p`.
function _secondary_conditional(d, p)
    meta = _unwrap_primary_censored(d)
    return _SecondaryConditional(
        meta.delay, meta.primary_event, meta.method,
        meta.lower, meta.upper, meta.interval, p, meta.logZ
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

Fields `delay`, `primary_event`, `method`, `lower`, `upper`, `interval`, `p`,
`logZ`. Always carries a truncation or an interval; the bare untruncated case
is a `_ShiftedDelayCore` instead.
"""
struct _SecondaryConditional{D, E, M, B, I, P <: Real, Z} <:
    UnivariateDistribution{Continuous}
    delay::D
    primary_event::E
    method::M
    lower::B
    upper::B
    interval::I
    p::P
    logZ::Z
end

function _SecondaryConditional(delay, primary_event, lower, upper, interval, p)
    lb, ub = promote(lower, upper)
    logZ = _compute_secondary_logZ(
        delay, primary_event, AnalyticalSolver(), lb, ub
    )
    return _SecondaryConditional(
        delay, primary_event, AnalyticalSolver(), lb, ub, interval, p, logZ
    )
end

function _compute_secondary_logZ(delay, primary_event, method, lower, upper)
    (isinf(lower) && isinf(upper)) && return nothing
    pc = primary_censored(delay, primary_event; method = method)
    max_total = maximum(delay) + maximum(primary_event)
    min_total = minimum(delay) + minimum(primary_event)
    hi = (isinf(upper) || upper >= max_total) ? one(float(upper)) :
        cdf(pc, upper)
    lo = (isinf(lower) || lower <= min_total) ? zero(float(lower)) :
        cdf(pc, lower)
    return log(hi - lo)
end

# Whether the truncation keeps any of the law's mass.
_has_mass(::Nothing) = true
_has_mass(logZ) = logZ > -Inf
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
    c_hi = _continuous_upper(d.delay, d.upper, d.p)
    return _interval_maximum(d.interval, c_hi)
end
_interval_maximum(::Nothing, c_hi) = c_hi
function _interval_maximum(width::Real, c_hi)
    isinf(c_hi) && return float(c_hi)
    fl = _floor_to_interval(c_hi, width)
    return fl < c_hi ? fl : fl - width
end
function _interval_maximum(boundaries::AbstractVector, c_hi)
    for i in (length(boundaries) - 1):-1:1
        boundaries[i] < c_hi && return boundaries[i]
    end
    return boundaries[1]
end

# The observed `y` is in support inside the truncation and delay windows. With
# interval censoring the floored `y` is the start of its interval `[lo, hi)`,
# which must have positive overlap with `[c_lo, c_hi)`; the continuous case
# tests `y` itself against both truncation bounds and shifted delay support.
insupport(d::_SecondaryConditional, y::Real) = _insupport(d.interval, d, y)
function _insupport(interval, d::_SecondaryConditional, y::Real)
    lo, hi = _interval_bounds(interval, y)
    c_lo = _continuous_lower(d.delay, d.lower, d.p)
    c_hi = _continuous_upper(d.delay, d.upper, d.p)
    return hi > c_lo && lo < c_hi
end
function _insupport(::Nothing, d::_SecondaryConditional, y::Real)
    return d.lower <= y <= d.upper && _insupport(d.delay, y - d.p)
end

function logpdf(d::_SecondaryConditional, y::Real)
    return _secondary_logpdf(d.interval, d, y)
end
pdf(d::_SecondaryConditional, y::Real) = exp(logpdf(d, y))

# An interval-censored / truncated pipeline secondary has no closed-form CDF,
# quantile or mean; it is scored through `logpdf`/`pdf` and drawn with `rand`.
# Defining these here keeps the `PrimaryConditional` dispatch total -- the bare
# `_ShiftedDelayCore` form carries real versions, this pipeline form raises an
# explanatory error instead of a bare `MethodError`. `logcdf`/`ccdf` fall
# through to the generics over `cdf`.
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

# Interval-censored secondary: the mass of the total `p + delay` over the
# interval `[lo, hi)` containing `y`, clamped to `[c_lo, c_hi]` and scaled by Z.
function _secondary_logpdf(interval, d::_SecondaryConditional, y::Real)
    lo_raw, hi_raw = _interval_bounds(interval, y)
    c_lo = _continuous_lower(d.delay, d.lower, d.p)
    c_hi = _continuous_upper(d.delay, d.upper, d.p)
    lo = max(lo_raw, c_lo) - d.p
    hi = min(hi_raw, c_hi) - d.p
    hi > lo && _has_mass(d.logZ) || return oftype(float(y) - float(d.p), -Inf)
    mass = _delay_cdf(d.delay, hi) - _delay_cdf(d.delay, lo)
    mass > zero(mass) || return oftype(log(float(mass)), -Inf)
    return log(mass) - _logZ_or_zero(d.logZ, mass)
end

# Delay cdf contributing zero below its support and one above its support
# (the below-primary clamp can put the lower edge at the boundary). Omitting
# the sub-support term rather than calling `cdf` there keeps the value and gives
# a finite AD gradient (`d/dσ cdf(LogNormal, 0)` is `0 * Inf = NaN`), while
# typing the constant boundary with `partype(delay)` avoids `Float64`/`Dual`
# type splits and `cdf_ad_safe` keeps `Gamma` shape derivatives differentiable.
@inline function _delay_cdf(delay, x)
    T = promote_type(typeof(float(x)), _partype(delay))
    x <= minimum(delay) && return zero(T)
    x >= maximum(delay) && return one(T)
    return _cdf_ad_safe(delay, x)
end

# Continuous secondary (truncated but not interval-censored): the shifted delay
# density inside the truncation window, scaled by Z.
function _secondary_logpdf(::Nothing, d::_SecondaryConditional, y::Real)
    (d.lower <= y <= d.upper && _insupport(d.delay, y - d.p)) ||
        return oftype(float(y) - float(d.p), -Inf)
    lp = logpdf(d.delay, y - d.p)
    _has_mass(d.logZ) || return oftype(lp, -Inf)
    return lp - _logZ_or_zero(d.logZ, lp)
end

# Draw an observed time given `p`: the total `p + delay` restricted to valid
# support and bounds, then floored to its interval (the continuous total when
# there is no interval). For interval-censored pipelines `upper` is strict and
# the floored bin start must stay strictly below `upper` (plus inside
# `[boundaries[1], boundaries[end])` for arbitrary boundaries) so every draw has
# finite `logpdf`.
function _in_secondary_support(interval::Real, upper, lower, total)
    lower <= total < upper || return false
    return _floor_to_interval(total, interval) < upper
end
function _in_secondary_support(boundaries::AbstractVector, upper, lower, total)
    (lower <= total < upper && boundaries[1] <= total < boundaries[end]) ||
        return false
    return first(_interval_bounds(boundaries, total)) < upper
end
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
_floor_observed(interval, total) = first(_interval_bounds(interval, total))
_floor_observed(::Nothing, total) = total

# Map an absent `Truncated` bound (`nothing`) to the open end.
_bound_or(::Nothing, default) = default
_bound_or(x, _) = x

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

# Interval-censored pipeline: the interval-censored, truncated secondary mass
# per record, scaled by Z and restricted by each primary. A regular-width
# interval takes the one-tape array path; arbitrary boundaries fall back to the
# per-record scalar conditional (correctness over the one-tape path for that
# rarer spec).
function _latent_batched_logpdf(
        d::IntervalCensored, ys::AbstractVector,
        ps::AbstractVector
    )
    return _batched_secondary(d, ys, ps)
end
# Truncated-only pipeline: the continuous shifted-delay secondary per record
# (interval `nothing`), mirroring the interval-censored method.
function _latent_batched_logpdf(
        d::Truncated, ys::AbstractVector,
        ps::AbstractVector
    )
    return _batched_secondary(d, ys, ps)
end
function _batched_secondary(d, ys::AbstractVector, ps::AbstractVector)
    meta = _unwrap_primary_censored(d)
    return _batched_pipeline_logpdf(
        meta.interval, meta.delay, meta.primary_event, meta.method,
        meta.lower, meta.upper, meta.logZ, ys, ps
    )
end

# Regular-width interval: one vectorised pass. The interval `[lo, hi)`
# containing each `y` is truncated to `[c_lo, c_hi)` (with the `_delay_cdf`
# guard omitting sub-support terms), and the pipeline's `logZ` is subtracted
# once per record. Infeasible records (`hi <= lo`) or float underflow
# (`mass <= 0`) return `-Inf` while keeping `max(mass, tiny)` finite inside the
# unselected `ifelse` branch so AD gradients remain finite.
function _batched_pipeline_logpdf(
        width::Real, delay, pe, method,
        lower, upper, logZ, ys, ps
    )
    los = _floor_to_interval.(ys, width)
    his = los .+ width
    min_d = minimum(delay)
    max_d = maximum(delay)
    lo_total = isfinite(min_d) ? max.(los, lower, ps .+ min_d) :
        max.(los, lower)
    hi_total = isfinite(max_d) ? min.(his, upper, ps .+ max_d) :
        min.(his, upper)
    lo = lo_total .- ps
    hi = hi_total .- ps
    mass = _delay_cdf.(Ref(delay), hi) .- _delay_cdf.(Ref(delay), lo)
    tiny = floatmin(float(promote_type(eltype(ys), typeof(width))))
    logterms = @. ifelse(
        (hi > lo) & (mass > zero(mass)), log(max(mass, tiny)),
        oftype(mass, -Inf)
    )
    lz = _logZ_or_zero(logZ, zero(eltype(logterms)))
    total = sum(logterms)
    _has_mass(logZ) || return oftype(total, -Inf)
    return total - length(ys) * lz
end

# Arbitrary boundaries or a continuous (no-interval) window: score each record
# via the scalar secondary conditional and sum.
function _batched_pipeline_logpdf(
        interval, delay, pe, method,
        lower, upper, logZ, ys, ps
    )
    return sum(
        _secondary_logpdf(
            interval,
            _SecondaryConditional(
                delay, pe, method, lower, upper, interval, ps[i], logZ
            ),
            ys[i]
        )
            for i in eachindex(ys, ps)
    )
end
