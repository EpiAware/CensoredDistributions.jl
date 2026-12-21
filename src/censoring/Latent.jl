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

julia> using CensoredDistributions: latent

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

julia> using CensoredDistributions: latent, marginal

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
            in_support = _in_secondary_support(
                meta.interval, meta.upper, meta.lower, total
            )
            if in_support
                observed = _floor_observed(meta.interval, total)
                return (primary = p, observed = observed)
            end
        end
        throw(
            ErrorException(
                "could not draw an in-bounds latent observation after " *
                    "10000 tries; the truncation or interval bounds may be " *
                    "inconsistent with the support"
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

Joint log density of a [`latent`](@ref) record `x = [primary, observed]`: the
primary prior density plus the [`PrimaryConditional`](@ref) of the observed
time given the primary,
`logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)`.
The labelled `NamedTuple` `(primary = ..., observed = ...)` is also accepted.

To score observed times against known primaries, use
[`PrimaryConditional`](@ref)`(d, p)` (one record) or `PrimaryConditional(d, ps)`
(many records sharing `d`).

See also: [`PrimaryConditional`](@ref), [`rand`](@ref)
"
function logpdf(d::Latent, x::AbstractVector)
    length(x) == 2 || throw(
        DimensionMismatch(
            "latent record vector must have length 2 " *
                "([primary, observed]); got $(length(x))"
        )
    )
    p = x[1]
    y = x[2]
    return logpdf(get_primary_event(d), p) + logpdf(PrimaryConditional(d, p), y)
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

# The joint `[primary, observed]` moments (and any untruncated observed
# marginal) have no closed form in general, so estimate numeric components from
# a fixed-seed Monte Carlo sample of `d` itself (keeping `mean`/`var`/`std`
# deterministic and consistent with truncation selection on `primary`).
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

Conditional on a known primary, use [`PrimaryConditional`](@ref)`(d, p)`.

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
