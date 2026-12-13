# `get_dist` and `get_dist_recursive` are the shared EpiAwareADTools
# generics. This package adds `get_dist` methods for its own wrappers;
# EpiAwareADTools' `get_dist_recursive` unwraps through them.

@doc raw"""

The delay distribution of a primary-censored distribution.

Returns the distribution of times from the primary event to observation.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1)))
```
"""
get_dist(d::PrimaryCensored) = d.dist

@doc raw"""

The continuous distribution an interval-censored distribution discretises.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(interval_censored(Normal(5, 2), 1.0))
```
"""
get_dist(d::IntervalCensored) = d.dist

@doc raw"""

The component distributions of a convolved distribution, as a vector.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(convolve_distributions(Gamma(2, 1), LogNormal(0, 1)))
```
"""
get_dist(d::Convolved) = collect(d.components)

@doc raw"""

The distribution a weighted distribution wraps.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(weight(Normal(0, 1), 2.0))
```
"""
get_dist(d::Weighted) = d.dist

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
```julia
using CensoredDistributions, Distributions

d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
get_primary_event(d)
```
"""
get_primary_event(d) = _unwrap_primary_censored(d).primary_event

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
