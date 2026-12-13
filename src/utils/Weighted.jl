@doc raw"""

A distribution wrapper that applies a weight to the log-probability of an
underlying distribution.
This is primarily used where observations have associated counts or weights.

Only the `logpdf` method is affected by the weight - all other methods (pdf,
cdf, sampling, etc.) delegate directly to the underlying distribution.

# Weight Types Supported

The `Weighted` struct supports three different weight scenarios:

1. **Real weights**: Constructor weight is a specific value (e.g., `2.5`)
2. **Missing weights**: Constructor weight is `missing`, allowing weights to be
   provided at observation time via joint observations `(value = x, weight = w)`
3. **Zero weights**: Handled specially to return `-Inf` and avoid NaN from
   `0 * -Inf`

# Examples
```jldoctest
using CensoredDistributions, Distributions

# Single weighted observation
d = LogNormal(1.5, 0.5)
wd = weight(d, 10.0)  # Observation with weight/count of 10

# Weighted log-probability calculation
observed_value = 2.0
weighted_logpdf = logpdf(wd, observed_value)

# Compare with manual calculation
manual_logpdf = 10.0 * logpdf(d, observed_value)
weighted_logpdf ≈ manual_logpdf

# output

true
```
"""
struct Weighted{D, T <: Union{Real, Missing}, S <: ValueSupport} <:
    UnivariateDistribution{S}
    "The underlying distribution being weighted."
    dist::D
    "The weight to apply to log-probabilities."
    weight::T

    function Weighted(
            dist::D, weight::T
        ) where {D, T <: Union{Real, Missing}}
        _check_dist(dist, "dist")
        if !ismissing(weight) && weight < 0
            throw(ArgumentError("weight must be non-negative"))
        end
        return new{D, T, _value_support(D)}(dist, weight)
    end
end

# Constructor functions.

@doc raw"""

Create a weighted distribution where the log-probability is scaled by `w`.

A `Weighted` distribution will contribute `w * logpdf(dist, x)` to the
log-probability when evaluating `logpdf(weighted_dist, x)`.
Unlike an ad hoc `w * logpdf(dist, x)` term in model code, the result is
still a real distribution whose sampling delegates to `dist`, so a
Turing.jl model (or any PPL built on Distributions.jl) that uses it stays a
complete generative model with working prior and posterior-predictive
simulation.

# Examples
```jldoctest
using CensoredDistributions, Distributions

# For aggregated count data
y_obs = 3.5  # Observed value
n_count = 25  # Number of times this value was observed

d = Normal(2.0, 1.0)
weighted_d = weight(d, n_count)

# Weighted log-probability calculation
weighted_logpdf = logpdf(weighted_d, y_obs)
weighted_logpdf ≈ n_count * logpdf(d, y_obs)

# output

true
```
"""
function weight(dist, w::Real)
    return Weighted(dist, w)
end

@doc raw"""

Return the distribution unweighted when the weight is `nothing`.

This lets callers thread an optional weight through `weight(dist, w)` and pass
`nothing` to mean \"no weight\": the distribution is returned unchanged.

# Examples
```jldoctest
using CensoredDistributions, Distributions

d = Normal(2.0, 1.0)
weight(d, nothing) === d

# output

true
```
"""
function weight(dist, ::Nothing)
    return dist
end

@doc raw"""

Create a product distribution of weighted distributions, each with a different
weight.

A `Product` distribution of `Weighted` distributions suitable for vectorised
observations.

# Arguments
- `dist`: The univariate distribution to be replicated and weighted for each observation
- `weights`: Vector of weights to apply to each copy of the distribution

# Examples
```jldoctest
using CensoredDistributions, Distributions

y_obs = [3.5, 4.2, 3.8]  # Observed values
n_counts = [25, 10, 15]  # Counts for each observation

d = Normal(2.0, 1.0)
weighted_dists = weight(d, n_counts)

# Weighted log-probability calculation
weighted_logpdf = logpdf(weighted_dists, y_obs)
weighted_logpdf ≈ sum(n_counts .* logpdf.(d, y_obs))

# output

true
```

# See also
- [`Weighted`](@ref): The underlying weighted distribution type
"""
function weight(dist, weights::AbstractVector{<:Real})
    return product_distribution([Weighted(dist, w) for w in weights])
end

@doc raw"""

Create a product distribution of weighted distributions, where each
distribution has its own weight.

A `Product` distribution of `Weighted` distributions suitable for vectorised
observations with different distributions.

# Examples
```jldoctest
using CensoredDistributions, Distributions

y_obs = [3.5, 4.2, 3.8]  # Observed values
dists = [Normal(2.0, 0.5), Normal(2.5, 0.8), Normal(1.8, 0.6)]
n_counts = [25, 10, 15]  # Counts for each observation
weighted_dists = weight(dists, n_counts)
length(weighted_dists)

# output

3
```
"""
function weight(
        dists::AbstractVector,
        weights::AbstractVector{<:Real}
    )
    length(dists) == length(weights) ||
        throw(
        ArgumentError(
            "number of distributions must equal number of weights"
        )
    )
    return product_distribution(
        [Weighted(d, w) for (d, w) in zip(dists, weights)]
    )
end

@doc raw"""

Create a weighted distribution with missing constructor weight.

Useful for creating distributions where weights will be provided at observation
time. Uses `missing` as constructor weight, enabling observation weight to be
used directly.

# Examples
```jldoctest
using CensoredDistributions, Distributions

d = Normal(2.0, 0.5)

# Create weighted distribution with missing constructor weight
weighted_dist = weight(d)

# Weight provided at observation time via joint observations
round(logpdf(weighted_dist, (value = 3.5, weight = 25)); digits = 4)

# output

-118.1448
```
"""
function weight(dist)
    return Weighted(dist, missing)
end

@doc raw"""

Create a product distribution of weighted distributions with missing constructor
weights.

Useful for creating distributions where weights will be provided at observation
time. Each distribution uses `missing` as constructor weight, enabling
observation weight to be used directly.

# Examples
```jldoctest
using CensoredDistributions, Distributions

y_obs = [3.5, 4.2, 3.8]  # Observed values
dists = [Normal(2.0, 0.5), Normal(2.5, 0.8), Normal(1.8, 0.6)]

# Create weighted distributions with missing constructor weights
weighted_dists = weight(dists)

# Weights provided at observation time via joint observations
round(logpdf(weighted_dists, (values = y_obs, weights = [25, 10, 15])); digits = 4)

# output

-237.1359
```
"""
function weight(dists::AbstractVector)
    return product_distribution(
        [Weighted(d, missing) for d in dists]
    )
end

# Distributions.jl interface - basic properties.

# Weight doesn't affect element type.
Base.eltype(::Type{<:Weighted{D, T}}) where {D, T} = _dist_eltype(D)
minimum(d::Weighted) = minimum(get_dist(d))
maximum(d::Weighted) = maximum(get_dist(d))
insupport(d::Weighted, x::Real) = _insupport(get_dist(d), x)
params(d::Weighted) = (params(get_dist(d))..., d.weight)

# Probability density functions.

@doc raw"""

Return the probability density from the underlying distribution (unweighted).

See also: [`logpdf`](@ref)
"""
function pdf(d::Weighted, x::Real)
    return pdf(get_dist(d), x)
end

# The `-Inf` sentinel for a missing or zero weight, seeded from the promoted
# weight/distribution type so ForwardDiff Duals survive the zero-weight branch
# without evaluating the underlying logpdf.
function _weight_sentinel(dist, weight)
    wtype = ismissing(weight) ? Bool : typeof(weight)
    T = float(promote_type(wtype, _dist_eltype(typeof(dist))))
    return oftype(zero(T), -Inf)
end

# Weighted logpdf computation with validation. Missing or zero weights
# short-circuit to the `-Inf` sentinel.
function _logpdf(dist, value, weight)
    if ismissing(weight) || weight == 0
        return _weight_sentinel(dist, weight)
    end
    return weight * logpdf(dist, value)
end

@doc raw"""

Return the weighted log-probability for scalar observations.

See also: [`pdf`](@ref)
"""
function logpdf(d::Weighted, x::Real)
    return _logpdf(get_dist(d), x, d.weight)
end

@doc raw"""

Return the weighted log-probability for a vector of observations, per point.

The whole batch reaches the base distribution in one `logpdf` call when it
provides a batched implementation, then the weight applies elementwise with
the scalar missing/zero-weight sentinel semantics (`-Inf` per point,
AD-safe promoted eltype). A vector observation on a single `Weighted` is
per-point (a vector result), unlike the `Product{<:Weighted}` joint-scalar
convention.

See also: [`pdf`](@ref)
"""
function logpdf(d::Weighted, x::AbstractVector{<:Real})
    w = d.weight
    if ismissing(w) || w == 0
        return fill(_weight_sentinel(get_dist(d), w), length(x))
    end
    return w .* map(Base.Fix1(logpdf, get_dist(d)), x)
end

@doc raw"""

Return the weighted log-probability for joint observations as NamedTuple.

Combines constructor weight with observation weight via multiplication.
Expected format: `(value = x, weight = w)`.

See also: [`pdf`](@ref)
"""
function logpdf(d::Weighted, obs::NamedTuple{(:value, :weight)})
    final_weight = combine_weights(d.weight, obs.weight)
    return _logpdf(get_dist(d), obs.value, final_weight)
end

# Product distribution logpdf methods.

# A product of `Weighted` components. `product_distribution` returns a
# `Product` when every component shares one value support and a
# `ProductDistribution` when the supports are mixed (e.g. a continuous and a
# discrete law).
const _WeightedProduct = Union{
    Product{<:ValueSupport, <:Weighted, <:AbstractVector{<:Weighted}},
    Distributions.ProductDistribution{1, 0, <:AbstractVector{<:Weighted}},
}
_weighted_components(d::Product) = d.v
_weighted_components(d::Distributions.ProductDistribution) = d.dists

# Product logpdf computation over a vector of `Weighted` components. Missing
# or zero weights give the `-Inf` sentinel.
function _logpdf_product(d::_WeightedProduct, values, obs_weights)
    components = _weighted_components(d)
    logpdfs = [logpdf(wd.dist, v) for (wd, v) in zip(components, values)]
    final_weights = combine_weights([wd.weight for wd in components], obs_weights)
    if any(ismissing, final_weights) || any(w -> w == 0, final_weights)
        # Seeded from the logpdf values so ForwardDiff Duals survive.
        return isempty(logpdfs) ? -Inf : oftype(float(first(logpdfs)), -Inf)
    end
    return sum(final_weights .* logpdfs)
end

@doc raw"""

Efficient vectorised log-probability computation for
Product{<:ValueSupport, <:Weighted} with joint observations.

Handles joint observations and weight stacking.
Expected format: `(values = [...], weights = [...])`.

See also: [`logpdf`](@ref)
"""
function logpdf(d::_WeightedProduct, obs::NamedTuple{(:values, :weights)})
    return _logpdf_product(d, obs.values, obs.weights)
end

@doc raw"""

Efficient vectorised log-probability computation for
Product{<:ValueSupport, <:Weighted} with vector observations.

See also: [`logpdf`](@ref)
"""
function logpdf(d::_WeightedProduct, x::AbstractVector{<:Real})
    return _logpdf_product(d, x, missing)  # No observation weights
end

# Log-likelihood methods for weighted distributions.

@doc raw"""

Compute log-likelihood for single Weighted distribution with joint observations.

Handles joint observations as NamedTuple: `(value = x, weight = w)`.

See also: [`logpdf`](@ref)
"""
function loglikelihood(d::Weighted, obs::NamedTuple{(:value, :weight)})
    return logpdf(d, obs)
end

@doc raw"""

Compute log-likelihood for single Weighted distribution with vectorised joint
observations.

Handles joint observations as NamedTuple: `(values = [...], weights = [...])`.
This is useful when a single weighted distribution is used with multiple
observations.

See also: [`logpdf`](@ref)
"""
function loglikelihood(d::Weighted, obs::NamedTuple{(:values, :weights)})
    # For single distribution with multiple observations, sum logpdf results.
    return sum(
        logpdf(d, (value = v, weight = w))
            for (v, w) in zip(obs.values, obs.weights)
    )
end

@doc raw"""

Compute log-likelihood for Product{<:ValueSupport, <:Weighted} with joint
observations.

Handles joint observations as NamedTuple: `(values = [...], weights = [...])`.

See also: [`logpdf`](@ref)
"""
function loglikelihood(
        d::_WeightedProduct,
        obs::NamedTuple{(:values, :weights)}
    )
    return logpdf(d, obs)
end

# Other distribution interface methods (delegate to underlying distribution).

# Summary statistics describe the underlying distribution: the weight only
# affects `logpdf`, so these delegate directly. `mean`/`var` are imported at
# the top of the module; the rest are extended by qualified name.
for f in (:mean, :var, :std, :mode, :median, :skewness, :kurtosis, :entropy)
    @eval Distributions.$f(d::Weighted) = Distributions.$f(get_dist(d))
end

@doc raw"""

Compute the cumulative distribution function (delegates to underlying
distribution).

See also: [`logcdf`](@ref)
"""
function cdf(d::Weighted, x::Real)
    return cdf_ad_safe(get_dist(d), x)
end

@doc raw"""

Compute the log cumulative distribution function (delegates to underlying
distribution).

See also: [`cdf`](@ref)
"""
function logcdf(d::Weighted, x::Real)
    return logcdf_ad_safe(get_dist(d), x)
end

@doc raw"""

Compute the complementary cumulative distribution function (delegates to
underlying distribution).

See also: [`cdf`](@ref)
"""
function ccdf(d::Weighted, x::Real)
    return ccdf_ad_safe(get_dist(d), x)
end

@doc raw"""

Compute the log complementary cumulative distribution function (delegates to
underlying distribution).

See also: [`logcdf`](@ref)
"""
function logccdf(d::Weighted, x::Real)
    return logccdf_ad_safe(get_dist(d), x)
end

# Vector observations evaluate the base distribution per point (the weight
# only touches `logpdf`). Per-point results, unlike Product{<:Weighted}.
for f in (:pdf, :cdf, :logcdf, :ccdf, :logccdf)
    @eval function Distributions.$f(d::Weighted, x::AbstractVector{<:Real})
        return map(Base.Fix1(Distributions.$f, get_dist(d)), x)
    end
end

@doc raw"""

Compute the quantile function (delegates to underlying distribution).

See also: [`cdf`](@ref)
"""
function quantile(d::Weighted, p::Real)
    return quantile(get_dist(d), p)
end

@doc raw"""

Generate a random sample (delegates to underlying distribution).

See also: [`quantile`](@ref)
"""
Base.rand(rng::AbstractRNG, d::Weighted) = rand(rng, get_dist(d))

@doc raw"""

Create a sampler for efficient sampling (delegates to underlying distribution).

See also: [`rand`](@ref)
"""
# The weight never touches sampling, so batch sampling uses the base
# distribution's specialised sampler directly. Re-wrapping it in `Weighted`
# would crash for bases whose sampler is a dedicated sampler object rather
# than a distribution (Gamma, Poisson).
sampler(d::Weighted{<:Distributions.Sampleable}) = sampler(get_dist(d))
sampler(d::Weighted) = d

# Helper functions for observation and weight processing.

@doc raw"""

Combine constructor weight with observation weight using dispatch-based rules.

Weight combination rules:
- `missing, missing → missing` (both missing means no weight)
- `w1, missing → w1` (use constructor weight)
- `missing, w2 → w2` (use observation weight)
- `w1, w2 → w1 * w2` (multiply weights)

# Vector Extensions

For Product distributions, additional methods handle vectorised weight
combinations:
- `Vector, Vector → combine_weights.(vector1, vector2)` (element-wise
  combination)
- `Vector, missing → Vector` (keep constructor weights)
- `Vector, scalar → [combine_weights(w, scalar) for w in Vector]` (broadcast
  scalar)

"""
function combine_weights(::Missing, ::Missing)
    return missing
end

function combine_weights(w1, ::Missing)
    return w1
end

function combine_weights(::Missing, w2)
    return w2
end

function combine_weights(w1, w2)
    # Handle zero weights to avoid NaN from 0 * Inf. Seed the zero from the
    # promoted product type so all branches agree (and ForwardDiff Duals
    # are not stripped on the zero-weight branch).
    T = promote_type(typeof(w1), typeof(w2))
    (w1 == 0 || w2 == 0) && return zero(T)
    return w1 * w2
end

# Vector extensions for Product distributions.
function combine_weights(
        constructor_weights::AbstractVector, obs_weights::AbstractVector
    )
    return combine_weights.(constructor_weights, obs_weights)
end

function combine_weights(constructor_weights::AbstractVector, ::Missing)
    return constructor_weights
end

function combine_weights(constructor_weights::AbstractVector, obs_weight::Real)
    return [combine_weights(w, obs_weight) for w in constructor_weights]
end
