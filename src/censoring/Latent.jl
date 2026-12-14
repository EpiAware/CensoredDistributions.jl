@doc "

Latent-variable wrapper turning a primary-censored delay into its latent
representation, sampling the primary event time rather than integrating it out.

A latent primary-censored delay is multivariate over the event times
`[primary, observed]`: the primary event time is a sampled latent variable
rather than integrated out. `rand` produces `[primary, observed]` and
`logpdf([primary, observed])` is the primary prior plus the conditional of the
observed time given the primary.

Marginal versus latent is dispatch on the type: the plain
[`PrimaryCensored`](@ref) is the univariate marginal default, and wrapping it in
`Latent` selects the latent representation. Construct via [`latent`](@ref).

The `dist` field holds the wrapped primary-censored distribution.

# See also
- [`latent`](@ref): constructor
- [`PrimaryConditional`](@ref): the distribution of the observed time given the
  primary, scored and sampled here
- [`get_primary_event`](@ref): the primary prior sampled here
"
struct Latent{D} <: Distribution{Multivariate, Continuous}
    "The wrapped primary-censored distribution."
    dist::D
end

@doc "

Turn a primary-censored distribution into its latent representation.

Returns a [`Latent`](@ref) multivariate distribution over `[primary, observed]`.
A draw is a labelled `NamedTuple` `(primary = ..., observed = ...)`.

# Arguments
- `d`: A primary-censored distribution (for example from
  [`primary_censored`](@ref)).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> x = rand(latent(d));  # a labelled (primary, observed) record

julia> keys(x)
(:primary, :observed)

julia> 0 <= x.primary <= 1 && x.observed > x.primary
true
```

# See also
- [`marginal`](@ref): the inverse, recovering the wrapped marginal
  distribution.
"
latent(d::Latent) = d
function latent(d)
    _unwrap_primary_censored(d)
    return Latent(d)
end

@doc "

Recover the marginal distribution a [`latent`](@ref) wraps (the inverse of
`latent`).

`marginal(d)` is the inverse of [`latent`](@ref): it unwraps a [`Latent`](@ref)
back to the marginal distribution it carries, so `marginal(latent(d)) == d`. It
is idempotent, so a distribution that is not a `Latent` is returned unchanged,
giving
`marginal(d) == d` and `marginal(marginal(x)) == marginal(x)`. Use it to move
from the per-event latent view back to the collapsed marginal observed view.

# Arguments
- `d`: A [`Latent`](@ref) to unwrap, or any distribution (returned unchanged).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> marginal(latent(d)) == d
true
```

# See also
- [`latent`](@ref): the forward direction this inverts.
"
marginal(d::Latent) = d.dist
marginal(d) = d

Base.length(::Latent) = 2
Base.eltype(::Type{<:Latent{D}}) where {D} = eltype(D)
params(d::Latent) = params(d.dist)

@doc "

Draw a labelled latent event record `(primary = ..., observed = ...)`: a primary
event time from the primary prior, then the observed time from
[`PrimaryConditional`](@ref) given that primary. The draw is a `NamedTuple`
(self-labelling; the underlying scored representation is the vector
`[primary, observed]`).

See also: [`logpdf`](@ref)
"
function Base.rand(rng::AbstractRNG, d::Latent)
    return _rand_latent(rng, _unwrap_primary_censored(d.dist))
end

function _rand_latent(rng::AbstractRNG, meta)
    if _has_joint_selection(meta)
        for _ in 1:10_000
            p = rand(rng, meta.primary_event)
            total = p + rand(rng, meta.delay)
            if _in_secondary_support(meta.interval, meta.upper, meta.lower, total)
                return (primary = p, observed = _floor_observed(meta.interval, total))
            end
        end
        throw(
            ErrorException(
                "could not draw an in-bounds latent observation after 10000 tries; " *
                    "the truncation or interval bounds may be inconsistent with the support"
            )
        )
    end
    p = rand(rng, meta.primary_event)
    total = p + rand(rng, meta.delay)
    return (primary = p, observed = _floor_observed(meta.interval, total))
end

# Batch the count form into `n` independent labelled records, hoisting wrapper
# unwrapping once outside the draw loop. A `Latent` is multivariate but
# `rand(rng, d)` returns a labelled `NamedTuple`, not a numeric vector that can
# fill a matrix column, so the generic `rand(::Multivariate, ::Int)` matrix
# fallback recurses (StackOverflow). This terminating method returns one full
# record per draw, matching the record-aware `rand(d, rows)` batch shape. The
# `n::Integer` count form is disambiguated from `rand(d, rows::AbstractVector)`.
function Base.rand(rng::AbstractRNG, d::Latent, n::Integer)
    meta = _unwrap_primary_censored(d.dist)
    return [_rand_latent(rng, meta) for _ in 1:n]
end

# Disambiguate against Distributions' `rand(::Sampleable{Multivariate,
# Continuous}, ::Int)`: `Latent` is more specific in the distribution argument
# but `Int` ties on the count, so spell out the `Int` method explicitly.
function Base.rand(rng::AbstractRNG, d::Latent, n::Int)
    return invoke(
        rand, Tuple{AbstractRNG, Latent, Integer}, rng, d, n
    )
end

Base.rand(d::Latent, n::Integer) = rand(default_rng(), d, n)

# Disambiguate the no-rng count form against `rand(::Sampleable, ::Int...)`.
Base.rand(d::Latent, n::Int) = rand(default_rng(), d, n)

@doc "

Log density of a [`latent`](@ref) distribution over a vector argument, in two
forms selected by the `primary` keyword.

Without `primary`, the vector `x` is a single scored joint record
`[primary, observed]` and the result is the joint log density, the primary prior
density plus the [`PrimaryConditional`](@ref) of the observed time given the
primary, `logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)`.
The labelled `NamedTuple` `(primary = ..., observed = ...)` is also accepted and
converted internally.

With a `primary` vector, `x` is a vector of observed times and the result is the
*batched* conditional log density: each observed time is scored against its own
primary for the single distribution and the per-record log densities are summed,
in one vectorised pass, so `logpdf(latent(d), ys; primary = ps)` scores a whole
vector of records in place of a per-record loop. `ys` and `primary` must have
equal length. Each record is
truncated below by its own primary (see [`get_primary_event`](@ref)); a record
whose primary falls at or after its whole interval is infeasible and contributes
`-Inf`. This scales the latent form to many records; the marginal is the separate
[`PrimaryCensored`](@ref) default, recovered by `marginal(d)`.

See also: [`PrimaryConditional`](@ref), [`rand`](@ref)
"
function logpdf(d::Latent, x::AbstractVector; primary = nothing)
    return _latent_vector_logpdf(d, x, primary)
end

# No `primary`: `x` is the scored joint record `[primary, observed]`.
function _latent_vector_logpdf(d::Latent, x::AbstractVector, ::Nothing)
    length(x) == 2 || throw(
        DimensionMismatch(
            "latent record vector must have length 2 ([primary, observed]); got $(length(x))"
        )
    )
    p = x[1]
    y = x[2]
    return logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)
end

# A `primary` vector: `x` is a vector of observed times scored per record against
# its own primary for the single distribution, summed (the batched conditional).
# Delegates
# to `_latent_batched_logpdf`, dispatched on the wrapped distribution so the
# truncation pipeline scores in one vectorised pass (see `secondary_conditional`).
function _latent_vector_logpdf(
        d::Latent, ys::AbstractVector,
        primary::AbstractVector
    )
    length(ys) == length(primary) || throw(
        DimensionMismatch(
            "ys and primary must have equal length; got $(length(ys)) and " *
                "$(length(primary))"
        )
    )
    return _latent_batched_logpdf(d.dist, ys, primary)
end

# Accept the labelled NamedTuple draw directly without allocating a `[p, y]`
# intermediate vector. Keying is by name, so field order does not matter and
# unexpected or missing fields throw `ArgumentError`.
function logpdf(d::Latent, x::NamedTuple)
    p, y = _latent_record_pair(x)
    return logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)
end

function _latent_record_pair(x::NamedTuple)
    (length(x) == 2 && hasproperty(x, :primary) && hasproperty(x, :observed)) ||
        throw(
        ArgumentError(
            "a latent event record needs fields (:primary, :observed); got " *
                "$(collect(keys(x)))"
        )
    )
    return (x.primary, x.observed)
end

function insupport(d::Latent, x::AbstractVector)
    length(x) == 2 || return false
    return insupport(get_primary_event(d), x[1]) &&
        insupport(PrimaryConditional(d, x[1]), x[2])
end

function insupport(d::Latent, x::NamedTuple)
    (length(x) == 2 && hasproperty(x, :primary) && hasproperty(x, :observed)) ||
        return false
    return insupport(get_primary_event(d), x.primary) &&
        insupport(PrimaryConditional(d, x.primary), x.observed)
end

# Resolve the conditioning primary. A scalar density, tail or quantile of a
# latent distribution is conditional on its primary, so one must be passed;
# the density integrated over the primary is the marginal's.
_latent_primary(::Latent, primary::Real, ::Symbol) = primary
function _latent_primary(::Latent, ::Nothing, f::Symbol)
    throw(
        ArgumentError(
            "$(f) of a latent distribution is conditional on its primary " *
                "event; pass one with `$(f)(d, y; primary = p)`, or use " *
                "`$(f)(marginal(d), y)` for the distribution integrated over " *
                "the primary"
        )
    )
end

@doc "

Scalar observed density / tail / quantile of a [`latent`](@ref) distribution,
conditional on a primary event.

These scalar accessors are the latent conditional form: `logpdf(d, y; primary = p)`
is the deterministic [`PrimaryConditional`](@ref)`(d, p)` kernel. The `primary`
keyword is required; calling without it throws an `ArgumentError`. For the
observed distribution integrated over the primary, use [`marginal`](@ref)`(d)`.

See also: [`PrimaryConditional`](@ref), [`logpdf`](@ref)
"
function logpdf(d::Latent, y::Real; primary = nothing)
    return logpdf(PrimaryConditional(d, _latent_primary(d, primary, :logpdf)), y)
end

for f in (:pdf, :cdf, :logcdf, :ccdf, :logccdf)
    @eval function $f(d::Latent, y::Real; primary = nothing)
        return $f(PrimaryConditional(d, _latent_primary(d, primary, $(QuoteNode(f)))), y)
    end
end

# Quantile of the observed time given the primary. The bare primary-censored
# distribution has a closed-form conditional quantile; an interval/truncation
# pipeline conditional does not.
function quantile(d::Latent, q::Real; primary = nothing)
    return quantile(PrimaryConditional(d, _latent_primary(d, primary, :quantile)), q)
end

# The joint `[primary, observed]` moments (and any untruncated observed marginal)
# have no closed form in general, so estimate numeric components from a fixed-seed
# Monte Carlo sample of `d` itself (keeping `mean`/`var`/`std` deterministic and
# consistent with truncation selection on `primary`).
const _MOMENT_MC_SEED = 20260706
const _MOMENT_MC_SAMPLES = 100_000
function _has_joint_selection(meta)
    return isfinite(meta.lower) || isfinite(meta.upper) ||
        meta.interval isa AbstractVector
end
function _joint_moment_samples(meta)
    rng = Xoshiro(_MOMENT_MC_SEED)
    samples = [_rand_latent(rng, meta) for _ in 1:_MOMENT_MC_SAMPLES]
    return ([r.primary for r in samples], [r.observed for r in samples])
end

@doc "

Moments of a [`latent`](@ref) distribution as the length-2 vector over its
`[primary, observed]` marginals, covering `mean`, `var`, `std` and `median`.

For bare primary-censored delays (no secondary interval or truncation),
`mean` and `var` are closed-form sums over the independent primary and delay
components. When interval-censored or truncated, numeric moments are estimated
from a fixed-seed [`rand`](@ref) sample of `d` (using exact primary moments
unless truncation or arbitrary interval boundaries select on the primary). The
observed `median` uses the numeric marginal quantile. `std` is the elementwise
square root of `var`.

The per-primary conditional accessors (`quantile(d, q; primary)` and the scalar
density/tail) are the separate conditional view.

See also: [`quantile`](@ref), [`marginal`](@ref)
"
function mean(d::Latent)
    meta = _unwrap_primary_censored(d.dist)
    if !_has_joint_selection(meta) && isnothing(meta.interval)
        pm = mean(meta.primary_event)
        return [pm, pm + mean(meta.delay)]
    end
    prim, obs = _joint_moment_samples(meta)
    p_mean = _has_joint_selection(meta) ? mean(prim) : mean(meta.primary_event)
    return [p_mean, mean(obs)]
end

function var(d::Latent)
    meta = _unwrap_primary_censored(d.dist)
    if !_has_joint_selection(meta) && isnothing(meta.interval)
        pv = var(meta.primary_event)
        return [pv, pv + var(meta.delay)]
    end
    prim, obs = _joint_moment_samples(meta)
    p_var = _has_joint_selection(meta) ? var(prim) : var(meta.primary_event)
    return [p_var, var(obs)]
end

std(d::Latent) = sqrt.(var(d))

function median(d::Latent)
    meta = _unwrap_primary_censored(d.dist)
    p_med = if _has_joint_selection(meta)
        prim, _ = _joint_moment_samples(meta)
        median(prim)
    else
        median(meta.primary_event)
    end
    return [p_med, median(marginal(d))]
end
