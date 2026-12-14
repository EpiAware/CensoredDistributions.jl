# ============================================================================
# Abstract type: the primary-censored family the package dispatches on
# ============================================================================

"""
    AbstractPrimaryCensored

Supertype of the primary-censored family the package dispatches on:
`PrimaryCensored` (the primary-event-censored delay) and the latent
`PrimaryConditional` (the secondary conditioned on a realised primary). Core CD,
distinct from interval censoring, and it stays in the package. Univariate and
continuous, so non-parametric.

Required of a concrete subtype:

- `get_dist(d)` — the underlying delay distribution;
- `params(d)`;
- `logpdf(d, x)` finite on its support;
- `Base.show(io, d)`.

`double_interval_censored` is a constructor function, not a type: it returns a
pipeline (`interval_censored(truncated(primary_censored(...)))`) whose object
type is the outer wrapper, so there is no `DoubleIntervalCensored` type to place
under this supertype.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> d isa CensoredDistributions.AbstractPrimaryCensored
true

julia> PrimaryConditional(d, 0.5) isa CensoredDistributions.AbstractPrimaryCensored
true

julia> interval_censored(d, 1.0) isa CensoredDistributions.AbstractPrimaryCensored
false
```
"""
abstract type AbstractPrimaryCensored <: UnivariateDistribution{Continuous} end
