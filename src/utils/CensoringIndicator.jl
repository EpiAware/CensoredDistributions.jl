@doc "

A distribution wrapper that lets a per-record `Bool` flag select, at
scoring time, between the density of a distribution's censored (or
truncated, or interval-censored) form and the exact density of its
unwrapped form.

A dataset often mixes exact observations with bounded ones: some records
observed precisely, others only known to fall in an interval, or only
known to not yet have occurred by some time. `CensoringIndicator` lets
such a dataset be scored in one pass without splitting the data by
observation type: the wrapped distribution `dist` supplies the bounded
(censored) contribution directly, and its unwrapped form (via
[`get_dist`](@ref)) supplies the exact contribution.

`pdf`, `logpdf`, `cdf`, `logcdf`, `ccdf`, and `logccdf` all recognise a
joint observation `(value, censored)` and dispatch on `censored` the same
way; `quantile`, sampling, and the other basic distribution methods take
no observation to branch on, so they delegate directly to the wrapped
`dist`, exactly as if no indicator had been supplied.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> delay = LogNormal(1.5, 0.75);

julia> ic = interval_censored(delay, 1.0);  # whole-day bins

julia> d = indicate_censoring(ic);

julia> # A record only known to fall in its day-bin scores against the
       # interval-censored form, as a censored leaf with no indicator does.
       logpdf(d, (value = 2.0, censored = true)) == logpdf(ic, 2.0)
true

julia> # A record observed exactly scores against the underlying LogNormal.
       logpdf(d, (value = 2.0, censored = false)) == logpdf(delay, 2.0)
true
```
"
struct CensoringIndicator{D <: UnivariateDistribution} <:
    UnivariateDistribution{ValueSupport}
    "The wrapped (censored, truncated, or interval-censored) distribution."
    dist::D
end
Distributions.partype(d::CensoringIndicator) = _partype(d.dist)

@doc "

Wrap `dist` so that `pdf`, `logpdf`, `cdf`, `logcdf`, `ccdf`, and `logccdf`
on a joint observation `(value, censored)` can select the censored
contribution (`dist` itself) or the exact contribution (`dist` unwrapped
one level via [`get_dist`](@ref)) per record.

`dist` is typically already a censored, truncated, or interval-censored
distribution (e.g. built with [`interval_censored`](@ref),
[`primary_censored`](@ref), `Distributions.censored`, or
`Distributions.truncated`); the exact contribution is derived from it via
`get_dist`, so no second distribution needs to be constructed or kept in
sync by the caller.

# Arguments
- `dist`: The (typically censored/truncated) distribution to wrap.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> ic = interval_censored(LogNormal(1.5, 0.75), 1.0);

julia> d = indicate_censoring(ic);

julia> round(logpdf(d, (value = 2.0, censored = true)); digits = 4)
-1.8627
```

# See also
- [`CensoringIndicator`](@ref): the wrapper type this constructs.
- [`get_dist`](@ref): how the exact contribution's distribution is derived.
"
function indicate_censoring(dist::UnivariateDistribution)
    return CensoringIndicator(dist)
end

Base.eltype(::Type{<:CensoringIndicator{D}}) where {D} = eltype(D)
minimum(d::CensoringIndicator) = minimum(d.dist)
maximum(d::CensoringIndicator) = maximum(d.dist)
insupport(d::CensoringIndicator, x::Real) = insupport(d.dist, x)
params(d::CensoringIndicator) = params(d.dist)
quantile(d::CensoringIndicator, p::Real) = quantile(d.dist, p)
Base.rand(rng::AbstractRNG, d::CensoringIndicator) = rand(rng, d.dist)
sampler(d::CensoringIndicator) = sampler(d.dist)

# A bare number scores as the censored contribution. A joint observation
# `(value, censored)` picks the contribution from its own flag.
for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf)
    @eval $f(d::CensoringIndicator, x::Real) = $f(d.dist, x)
    @eval function $f(
            d::CensoringIndicator, obs::NamedTuple{(:value, :censored)}
        )
        return obs.censored ? $f(d, obs.value) :
            $f(get_dist(d.dist), obs.value)
    end
end

# Right censoring at `x` leaves the mass at or above it. `Censored` takes that
# from a survival that is wrong at the lower bound of a truncated count.
const _CensoredCount = CensoringIndicator{
    <:Distributions.Censored{<:Truncated{<:DiscreteUnivariateDistribution}},
}

function logpdf(d::_CensoredCount, x::Real)
    (x == d.dist.upper && x != d.dist.lower) || return logpdf(d.dist, x)
    law = d.dist.uncensored
    return logaddexp(_logccdf_ad_safe(law, x), logpdf(law, x))
end
pdf(d::_CensoredCount, x::Real) = exp(logpdf(d, x))

@doc "

Score a table of joint observations `(values, censored)`, one record per
index: the sum of each record's log density.

See also: [`logpdf`](@ref)
"
function loglikelihood(
        d::CensoringIndicator, obs::NamedTuple{(:values, :censored)}
    )
    return sum(
        logpdf(d, (value = v, censored = c))
            for (v, c) in zip(obs.values, obs.censored)
    )
end

@doc "

Score one joint observation `(value, censored)`, the same as [`logpdf`](@ref).
"
function loglikelihood(
        d::CensoringIndicator, obs::NamedTuple{(:value, :censored)}
    )
    return logpdf(d, obs)
end
