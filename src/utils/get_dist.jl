# `get_dist` and `get_dist_recursive` are the shared EpiAwareADTools
# generics; this package adds `get_dist` methods for its own wrappers, and
# `get_dist_recursive` unwraps through them.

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

# Unwrap this package's wrappers all the way down. A `Convolved` maps over its
# components, so the result is a vector, as for `get_dist`.
function get_dist_recursive(d::Union{PrimaryCensored, IntervalCensored})
    return get_dist_recursive(get_dist(d))
end
get_dist_recursive(d::Convolved) = map(get_dist_recursive, get_dist(d))
