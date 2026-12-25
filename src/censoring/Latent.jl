@doc "

Latent-variable wrapper turning a primary-censored delay into its latent
representation, sampling the primary event time rather than integrating it out.

`rand` produces `[primary, observed]` and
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
Distributions.partype(d::Latent) = _partype(d.dist)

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
Base.eltype(::Type{<:Latent{D}}) where {D} = float(eltype(D))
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
    if _is_truncated(meta)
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

# A draw is a labelled `NamedTuple`, which cannot fill a column of the matrix
# Distributions builds for a multivariate law, so `n` draws are a vector.
function Base.rand(rng::AbstractRNG, d::Latent, n::Integer)
    meta = _unwrap_primary_censored(d.dist)
    return [_rand_latent(rng, meta) for _ in 1:n]
end
Base.rand(d::Latent, n::Integer) = rand(default_rng(), d, n)
# The `Int` methods settle the ambiguity with Distributions' own.
function Base.rand(rng::AbstractRNG, d::Latent, n::Int)
    return invoke(rand, Tuple{AbstractRNG, Latent, Integer}, rng, d, n)
end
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

_is_truncated(meta) = isfinite(meta.lower) || isfinite(meta.upper)

@doc "

Moments of a [`latent`](@ref) distribution as the length-2 vector over its
`[primary, observed]` marginals, covering `mean`, `var`, `std` and `median`.

Bare primary-censored delays have closed forms, and the moments of an
interval-censored observed time are sums over its intervals. A truncation
favours some primary event times over others, so their moments, and those of a
truncated observed time with no intervals, are found by quadrature. The `median`
of the primary event under a truncation comes from a fixed-seed
[`rand`](@ref) sample of `d` and has no gradient. The observed `median` uses the
numeric marginal quantile. `std` is the elementwise square root of `var`.

Conditional on a known primary, use [`PrimaryConditional`](@ref)`(d, p)`.

See also: [`quantile`](@ref), [`marginal`](@ref)
"
mean(d::Latent) = _latent_moments(mean, d)
var(d::Latent) = _latent_moments(var, d)

function _latent_moments(moment::F, d) where {F}
    meta = _unwrap_primary_censored(d.dist)
    if isnothing(meta.interval) && !_is_truncated(meta)
        primary = moment(meta.primary_event)
        return [primary, primary + moment(meta.delay)]
    end
    primary = _is_truncated(meta) ?
        _score(_kept_primary_moment, d.dist, moment) :
        moment(meta.primary_event)
    observed = isnothing(meta.interval) ?
        _score(_kept_moment, d.dist, moment) : moment(d.dist)
    return [primary, observed]
end

# A moment of the primary event time, given that the total falls in the bounds.
function _kept_primary_moment(d, moment::F) where {F}
    (; delay, primary_event, lower, upper) = _unwrap_primary_censored(d)
    log_kept(p) = logpdf(primary_event, p) +
        logmass(delay, lower - p, upper - p)
    cuts = _primary_cuts(map_params(primal, d))
    from, to = minimum(primary_event), maximum(primary_event)
    return _moment_over(log_kept, moment, from, cuts, to)
end
# A moment of the total time inside the bounds.
function _kept_moment(d, moment::F) where {F}
    cuts = _total_cuts(map_params(primal, d))
    from = isfinite(minimum(d)) ? minimum(d) : first(cuts)
    to = isfinite(maximum(d)) ? maximum(d) : last(cuts)
    return _moment_over(y -> logpdf(d, y), moment, from, cuts, to)
end
# The mean or variance of the law with this log density, up to a constant, by
# quadrature between the cuts.
function _moment_over(log_density::L, moment::F, from, cuts, to) where {L, F}
    top = maximum(cut -> primal(log_density(cut)), cuts)
    density(x) = exp(log_density(x) - top)
    total = _integral(density, from, cuts, to)
    centre = _integral(x -> x * density(x), from, cuts, to) / total
    moment === mean && return centre
    return _integral(x -> (x - centre)^2 * density(x), from, cuts, to) / total
end
function _integral(f::F, from, cuts, to) where {F}
    solver = ConvolvedDistributions.GaussLegendre(; n = 16)
    piece(a, b) = ConvolvedDistributions.integrate(solver, f, a, b)
    total = piece(from, first(cuts)) + piece(last(cuts), to)
    for i in 2:length(cuts)
        total += piece(cuts[i - 1], cuts[i])
    end
    return total
end

# Where to split the integrals: the law's own quantiles, close together in its
# tails, and its corners. The answer does not vary with where they are, so they
# are plain numbers, marked as constant for Mooncake and Enzyme.
const _CUT_LEVELS = (
    1.0e-14, 1.0e-11, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-3, 0.01, 0.05, 0.2, 0.5,
    0.8, 0.95, 0.99, 1 - 1.0e-3, 1 - 1.0e-4, 1 - 1.0e-6, 1 - 1.0e-8,
    1 - 1.0e-11, 1 - 1.0e-14,
)
_quantiles(d) = Float64[_quantile(d, level) for level in _CUT_LEVELS]
function _primary_cuts(d)
    (; delay, primary_event, lower, upper) = _unwrap_primary_censored(d)
    from, to = minimum(primary_event), maximum(primary_event)
    # The mass kept changes fastest where a bound less the delay is in the
    # window.
    xs = [_quantiles(delay); minimum(delay)]
    cuts = [
        range(from, to; length = 17); _quantiles(primary_event);
        lower .- xs; upper .- xs
    ]
    return sort!(filter!(cut -> from < cut < to, cuts))
end
function _total_cuts(d)
    corners = ConvolvedDistributions.density_breaks(d.untruncated)
    cuts = Float64[_quantiles(d); corners...]
    return sort!(filter!(cut -> minimum(d) < cut < maximum(d), cuts))
end

std(d::Latent) = sqrt.(var(d))

const _MEDIAN_SEED = 20260706
const _MEDIAN_SAMPLES = 100_000
function median(d::Latent)
    meta = _unwrap_primary_censored(d.dist)
    p_med = if _is_truncated(meta)
        rng = Xoshiro(_MEDIAN_SEED)
        median(_rand_latent(rng, meta).primary for _ in 1:_MEDIAN_SAMPLES)
    else
        median(meta.primary_event)
    end
    return [p_med, median(marginal(d))]
end
