@doc "

Conditional distribution of the observed time given a realised primary `p`.

For a primary-censored distribution `d` with delay `get_dist(d)`, the observed
time is the primary plus the delay, so conditioning on a realised primary `p`
shifts the delay: `logpdf` scores `logpdf(get_dist(d), y - p)` (support `y > p`)
and `rand` returns `p + rand(get_dist(d))`.

When the distribution also carries secondary interval censoring and/or
truncation (a [`double_interval_censored`](@ref) pipeline), those modifiers are
kept on the secondary: conditioning on `p` keeps the interval censoring and the
truncation on the total time `p + delay`, rather than stripping to the bare
continuous delay. When truncated, `PrimaryConditional` carries the marginal
truncation normaliser ``Z_{\\text{marg}} = P(L \\le P + S \\le U)`` (read from
the pipeline's `Truncated` wrapper when present), so that
`pdf(PrimaryEvent(d), p) * pdf(PrimaryConditional(d, p), y)` equals the exact
truncated joint density and integrates over `p` to `pdf(marginal(d), y)`. For a
fixed `p`, `sum_y pdf(PrimaryConditional(d, p), y) = Z_p / Z_{\\text{marg}}`
rather than `1`, while `rand` draws from the conditional total restricted to
the truncation window.

[`Latent`](@ref) scores and samples this conditional:
`logpdf(PrimaryConditional(d, p), y)` scores an observed `y` and
`rand(PrimaryConditional(d, p))` draws one.

The `dist` field holds the primary-censored distribution (or the
interval/truncation pipeline over it); the `p` field holds the realised primary
event time.

# See also
- [`Latent`](@ref): the joint that reuses this conditional
- [`get_dist`](@ref): the delay distribution scored here
"
struct PrimaryConditional{D, P <: Real} <: AbstractPrimaryCensored
    "The primary-censored distribution (or its `Latent` / pipeline wrapper)."
    dist::D
    "The realised primary event time conditioned on."
    p::P

    function PrimaryConditional(dist::D, p::P) where {D, P <: Real}
        _unwrap_primary_censored(dist)
        return new{D, P}(dist, p)
    end
end
function Distributions.partype(d::PrimaryConditional)
    return promote_type(_partype(d.dist), typeof(float(d.p)))
end

# The law of the observed time given the primary `p`, chosen by the wrapped
# distribution: the delay shifted by `p` for a bare `PrimaryCensored`, and a
# `_SecondaryConditional` for an interval or truncation pipeline over one.
_conditional(d::PrimaryConditional) = _conditional(d.dist, d.p)
_conditional(d::PrimaryCensored, p) = _ShiftedDelayCore(d.dist, p)
# Unwrapping an unknown wrapper, such as a weight, would score a wrong density.
_conditional(d, p) = _throw_unsupported_conditional(d)

function _throw_unsupported_conditional(d)
    throw(
        ArgumentError(
            "conditioning a latent observation on its primary event is not " *
                "defined for $(typeof(d)); supported inner distributions are " *
                "PrimaryCensored, IntervalCensored, Truncated (and their " *
                "combinations). A wrapper that changes the delay density has " *
                "no defined primary-conditional — use the marginal form or " *
                "unwrap it."
        )
    )
end

@doc """
Internal continuous secondary of a bare primary-censored conditional: the delay
shifted by the primary, so `logpdf(y) == logpdf(delay, y - shift)` with support
`y > shift + minimum(delay)`. Fields `delay` and `shift` (the realised primary).
"""
struct _ShiftedDelayCore{D, S} <: UnivariateDistribution{Continuous}
    delay::D
    shift::S
end
Distributions.partype(d::_ShiftedDelayCore) =
    promote_type(_partype(d.delay), typeof(float(d.shift)))
minimum(d::_ShiftedDelayCore) = d.shift + minimum(d.delay)
maximum(d::_ShiftedDelayCore) = d.shift + maximum(d.delay)
insupport(d::_ShiftedDelayCore, y::Real) = _insupport(d.delay, y - d.shift)
logpdf(d::_ShiftedDelayCore, y::Real) = logpdf(d.delay, y - d.shift)
pdf(d::_ShiftedDelayCore, y::Real) = pdf(d.delay, y - d.shift)
cdf(d::_ShiftedDelayCore, y::Real) = _cdf_ad_safe(d.delay, y - d.shift)
logcdf(d::_ShiftedDelayCore, y::Real) = _logcdf_ad_safe(d.delay, y - d.shift)
ccdf(d::_ShiftedDelayCore, y::Real) = _ccdf_ad_safe(d.delay, y - d.shift)
logccdf(d::_ShiftedDelayCore, y::Real) = _logccdf_ad_safe(d.delay, y - d.shift)
quantile(d::_ShiftedDelayCore, q::Real) = d.shift + quantile(d.delay, q)
mean(d::_ShiftedDelayCore) = d.shift + mean(d.delay)
Base.rand(rng::AbstractRNG, d::_ShiftedDelayCore) = d.shift + rand(rng, d.delay)

minimum(d::PrimaryConditional) = minimum(_conditional(d))
maximum(d::PrimaryConditional) = maximum(_conditional(d))
insupport(d::PrimaryConditional, y::Real) = insupport(_conditional(d), y)
mean(d::PrimaryConditional) = mean(_conditional(d))
params(d::PrimaryConditional) = (params(get_dist(d))..., d.p)
Base.eltype(::Type{<:PrimaryConditional{D}}) where {D} = eltype(D)

@doc "

Log density of the observed time `y` given the primary `p`. For a bare
primary-censored distribution this is the delay density at the implied gap,
`logpdf(get_dist(d), y - p)`; for an interval/truncation pipeline it is the
interval-censored, truncated mass of the total `p + delay`.

See also: [`pdf`](@ref)
"
logpdf(d::PrimaryConditional, y::Real) = _score_given(d.dist, d.p, y)

@doc "

Density of the observed time `y` given the primary `p`.

See also: [`logpdf`](@ref)
"
pdf(d::PrimaryConditional, y::Real) = pdf(_conditional(d), y)

@doc "

Cumulative distribution function of the observed time given the primary `p`
(bare secondary only; the interval/truncation pipeline scores via `logpdf`).

See also: [`logcdf`](@ref)
"
cdf(d::PrimaryConditional, y::Real) = cdf(_conditional(d), y)

@doc "

Log cumulative distribution function.

See also: [`cdf`](@ref)
"
logcdf(d::PrimaryConditional, y::Real) = logcdf(_conditional(d), y)

@doc "

Complementary cumulative distribution function of the observed time given the
primary `p` (bare secondary only; the interval/truncation pipeline scores via
`logpdf`).

See also: [`cdf`](@ref)
"
ccdf(d::PrimaryConditional, y::Real) = ccdf(_conditional(d), y)

@doc "

Log complementary cumulative distribution function.

See also: [`ccdf`](@ref)
"
logccdf(d::PrimaryConditional, y::Real) = logccdf(_conditional(d), y)

@doc "

Quantile (inverse CDF) of the observed time given the primary `p` (bare
secondary only; the interval/truncation pipeline has no closed-form quantile).

See also: [`cdf`](@ref)
"
quantile(d::PrimaryConditional, q::Real) = quantile(_conditional(d), q)

@doc "

Draw an observed time given the primary `p`. For a bare primary-censored
distribution this is `p + rand(get_dist(d))`; for a pipeline the total is
truncated to the bounds and floored to its interval.

See also: [`logpdf`](@ref)
"
Base.rand(rng::AbstractRNG, d::PrimaryConditional) = rand(rng, _conditional(d))
