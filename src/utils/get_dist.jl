# `get_dist` and `get_dist_recursive` are the shared ConvolvedDistributions
# generics. This package adds `get_dist` methods for its own wrappers;
# ConvolvedDistributions' `get_dist_recursive` unwraps through them.

@doc raw"""

The delay distribution of a primary-censored distribution.

Returns the distribution of times from the primary event to observation.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> get_dist(primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1)))
LogNormal distribution
Parameters:
  μ = 1.5
  σ = 0.75
```
"""
get_dist(d::PrimaryCensored) = d.dist

@doc raw"""

The continuous distribution an interval-censored distribution discretises.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> get_dist(interval_censored(Normal(5, 2), 1.0))
Normal distribution
Parameters:
  μ = 5.0
  σ = 2.0
```
"""
get_dist(d::IntervalCensored) = d.dist

@doc raw"""

Extract the primary event time distribution from a primary-censored distribution
or a censoring, truncation, or latent pipeline over one.

Returns the distribution of primary event times within the censoring window.
For a [`double_interval_censored`](@ref) or [`latent`](@ref) pipeline, this
walks the [`IntervalCensored`](@ref), `Truncated`, and [`Latent`](@ref)
wrappers down to the underlying [`PrimaryCensored`](@ref) node.

# Arguments
- `d`: A primary-censored distribution (or pipeline over one).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> CensoredDistributions.get_primary_event(d)
Uniform distribution
Parameters:
  a = 0.0
  b = 1.0
```
"""
get_primary_event(d::PrimaryCensored) = d.primary_event
get_primary_event(d::IntervalCensored) = get_primary_event(d.dist)
get_primary_event(d::Latent) = get_primary_event(d.dist)
get_primary_event(d::Truncated) = get_primary_event(d.untruncated)
get_primary_event(d) = _throw_unsupported_conditional(d)

@doc raw"""

Extract the delay distribution from a latent distribution.

Walks censoring, truncation, and latent wrappers down to the underlying
[`PrimaryCensored`](@ref) node and returns its delay distribution without
stripping wrappers inside `PrimaryCensored`.
"""
get_dist(d::Latent) = _unwrap_primary_censored(d.dist).delay

@doc raw"""

Extract the delay distribution from a primary-conditional distribution.

Walks censoring, truncation, and latent wrappers down to the underlying
[`PrimaryCensored`](@ref) node so the returned delay matches [`Latent`](@ref)
and [`PrimaryCensored`](@ref) regardless of intermediate wrappers.
"""
get_dist(d::PrimaryConditional) = _unwrap_primary_censored(d.dist).delay
