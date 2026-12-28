# Batched latent-form observation distributions: `PrimaryEvent` (the per-record
# primary prior) and `PrimaryConditional` (observed delays given the primaries).

@doc "

Prior over the within-window primary event time(s) of a latent fit, extracted
from the censored distribution(s) with [`get_primary_event`](@ref) so the user
feeds the delay distribution and `PrimaryEvent` pulls out the primary.

- `PrimaryEvent(d)` (scalar): the single record's primary prior,
  `get_primary_event(d)`; `rand(PrimaryEvent(d))` draws its one primary.
- `PrimaryEvent(d, n)`: `n` independent records that all have the primary prior
  of `d`, such as when every primary event is known to the day.
- `PrimaryEvent(dists)` (vector): the product of the per-record primary priors,
  so the per-record windows may differ and `rand(PrimaryEvent(dists))` draws
  one primary per record. The product form is a
  `Distributions.product_distribution`, which links natively when used as a
  prior in a probabilistic program.

Use `PrimaryEvent(d, n)` where one window stands for all records, even if the
records differ in other ways. Its type says that the records share a prior, so
Turing and Wren transform them together, which is many times faster to
differentiate. Where uniform windows differ only in width, draw each position in
the window from `Uniform(0, 1)` and multiply it by the width.

# Arguments
- `d` / `dists`: a censored distribution or a vector of them (for example
  [`double_interval_censored`](@ref) distributions, optionally
  [`latent`](@ref)-wrapped).
- `n`: the number of records.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> delay = LogNormal(1.5, 0.75);

julia> d1 = double_interval_censored(
           delay, Uniform(0, 1); upper = 8, interval = 1
       );

julia> d2 = double_interval_censored(
           delay, Uniform(0, 3); upper = 12, interval = 3
       );

julia> prior = PrimaryEvent([d1, d2]);  # product over per-record priors

julia> length(rand(prior))  # one primary per record
2

julia> logpdf(prior, [0.5, 1.5]) ≈ log(1 / 3)  # a plain distribution
true

julia> length(rand(PrimaryEvent(d1, 5)))  # five records with the prior of d1
5

julia> PrimaryEvent(d1)  # scalar: one record's primary prior
Uniform distribution
Parameters:
  a = 0.0
  b = 1.0
```

# See also
- [`PrimaryConditional`](@ref): the distribution of the observed delays given
  these primaries.
- [`get_primary_event`](@ref): the per-record primary prior read here.
"
PrimaryEvent(d) = get_primary_event(d)
function PrimaryEvent(dists::AbstractVector)
    return product_distribution(map(get_primary_event, dists))
end
function PrimaryEvent(d, n::Integer)
    return product_distribution(Fill(get_primary_event(d), n))
end

@doc """
Internal multivariate distribution backing the batched
`PrimaryConditional(dists, ps)`. Holds the per-record distributions `dists` and
their realised primaries `ps` (equal length); users build it through the public
`PrimaryConditional` constructor, not directly.
"""
struct _BatchedPrimaryConditional{DS <: AbstractVector, PS <: AbstractVector} <:
    Distribution{Multivariate, Continuous}
    dists::DS
    ps::PS
    function _BatchedPrimaryConditional(
            dists::AbstractVector,
            ps::AbstractVector
        )
        length(dists) == length(ps) || throw(
            DimensionMismatch(
                "dists and ps must have equal length; got " *
                    "$(length(dists)) and $(length(ps))"
            )
        )
        return new{typeof(dists), typeof(ps)}(dists, ps)
    end
end
function Distributions.partype(d::_BatchedPrimaryConditional)
    return mapreduce(
        _partype, promote_type, d.dists; init = float(eltype(d.ps))
    )
end

@doc "

Batched conditional distribution of observed delays given realised primaries.

`PrimaryConditional(dists, ps)` is a multivariate distribution over a vector of
per-record distributions, scoring each observed delay against its own primary in
one pass, so `logpdf(PrimaryConditional(dists, ps), obs)` replaces a per-record
loop. Per-record windows may differ. This complements the scalar
`PrimaryConditional(dist, p::Real)` kernel (see the struct docstring).

Each record's observed delay cannot precede its primary, so the secondary is
truncated below by the primary (see [`get_primary_event`](@ref)); a primary at
or after its whole interval is infeasible and scores `-Inf`.

# Arguments
- `dists`: a vector of per-record censored distributions.
- `ps`: the realised primary event time per record.

# See also
- [`PrimaryEvent`](@ref): the distribution of the primary event times these
  condition on.
"
function PrimaryConditional(dists::AbstractVector, ps::AbstractVector)
    return _BatchedPrimaryConditional(dists, ps)
end

Base.length(d::_BatchedPrimaryConditional) = length(d.dists)
Base.eltype(::Type{<:_BatchedPrimaryConditional}) = Float64

# A vector of observed delays is in support when every record is in the support
# of its own primary-conditional secondary.
function insupport(d::_BatchedPrimaryConditional, ys::AbstractVector)
    length(ys) == length(d.dists) || return false
    return all(
        insupport(_conditional(d.dists[i], d.ps[i]), ys[i])
            for i in eachindex(d.dists, ys)
    )
end

@doc "

Summed log density of a vector of observed delays under a batched
[`PrimaryConditional`](@ref): each delay scored against its record's primary via
the per-record conditional (secondary truncated below by the primary).
"
function logpdf(d::_BatchedPrimaryConditional, ys::AbstractVector)
    length(ys) == length(d.dists) || throw(
        DimensionMismatch(
            "ys and dists must have equal length; got $(length(ys)) and " *
                "$(length(d.dists))"
        )
    )
    isempty(ys) && return zero(eltype(d.ps))
    # An explicit loop rather than `sum` over a generator: the generator closure
    # stores the constant `ys` next to the active `ps`, which Enzyme cannot
    # prove inactive.
    i1 = firstindex(ys)
    acc = _score_given(d.dists[i1], d.ps[i1], ys[i1])
    for i in Iterators.drop(eachindex(d.dists, ys), 1)
        acc += _score_given(d.dists[i], d.ps[i], ys[i])
    end
    return acc
end

@doc "

Draw one observed delay per record from its primary-conditional secondary.
"
function Base.rand(rng::AbstractRNG, d::_BatchedPrimaryConditional)
    return [
        rand(rng, _conditional(d.dists[i], d.ps[i]))
            for i in eachindex(d.dists)
    ]
end

@doc """
    _SharedPrimaryConditional

Internal multivariate distribution backing `PrimaryConditional(d, ps)`: one
censored distribution `d` shared by every record, each observed delay scored
against its own primary in `ps`. Users build it through the public
`PrimaryConditional` constructor, not directly.
"""
struct _SharedPrimaryConditional{D, PS <: AbstractVector} <:
    Distribution{Multivariate, Continuous}
    dist::D
    ps::PS
end
function Distributions.partype(d::_SharedPrimaryConditional)
    return promote_type(_partype(d.dist), float(eltype(d.ps)))
end

@doc "

Conditional distribution of a vector of observed delays that share one censored
distribution, given each record's realised primary.

`PrimaryConditional(d, ps)` scores every observed delay against `d` conditional
on its own primary in `ps`, in one vectorised pass (one AD tape for a regular
interval), so `logpdf(PrimaryConditional(d, ps), ys)` replaces a per-record
loop. Use the vector-of-distributions form when the per-record windows differ.

# Arguments
- `d`: a censored distribution shared by every record (for example a
  [`double_interval_censored`](@ref) distribution, optionally
  [`latent`](@ref)-wrapped).
- `ps`: the realised primary event time per record.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = double_interval_censored(
           LogNormal(1.5, 0.75), Uniform(0, 1); upper = 10, interval = 1
       );

julia> ps = [0.2, 0.5, 0.9];

julia> logpdf(PrimaryConditional(d, ps), [3.0, 4.0, 2.0]) ≈
           sum(logpdf.(PrimaryConditional.(Ref(d), ps), [3.0, 4.0, 2.0]))
true
```
"
function PrimaryConditional(d::Distribution, ps::AbstractVector{<:Real})
    _unwrap_primary_censored(d)
    return _SharedPrimaryConditional(d, ps)
end

Base.length(d::_SharedPrimaryConditional) = length(d.ps)
Base.eltype(::Type{<:_SharedPrimaryConditional}) = Float64

function insupport(d::_SharedPrimaryConditional, ys::AbstractVector)
    length(ys) == length(d.ps) || return false
    return all(
        insupport(_conditional(d.dist, d.ps[i]), ys[i])
            for i in eachindex(d.ps, ys)
    )
end

function logpdf(d::_SharedPrimaryConditional, ys::AbstractVector)
    length(ys) == length(d.ps) || throw(
        DimensionMismatch(
            "ys and ps must have equal length; got $(length(ys)) and " *
                "$(length(d.ps))"
        )
    )
    return _latent_batched_logpdf(d.dist, ys, d.ps)
end

function Base.rand(rng::AbstractRNG, d::_SharedPrimaryConditional)
    return [rand(rng, _conditional(d.dist, p)) for p in d.ps]
end
