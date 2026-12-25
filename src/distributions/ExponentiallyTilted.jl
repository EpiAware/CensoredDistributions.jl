@doc """

A continuous distribution on interval [min, max] with exponential tilting
controlled by parameter r. This distribution generalises the uniform
distribution by allowing exponential weighting of values within the interval.

# Mathematical Definition

The probability density function is:
```math
f(x) = \\frac{r \\exp(r(x - \\text{min}))}{(\\exp(r(\\text{max} - \\text{min})) - 1)}
```
for x ∈ [min, max] and r ≠ 0.

The cumulative distribution function is:
```math
F(x) = \\frac{\\exp(r(x - \\text{min})) - 1}{\\exp(r(\\text{max} - \\text{min})) - 1}
```
for x ∈ [min, max].

The quantile function (inverse CDF) is:
```math
F^{-1}(p) = \\text{min} +
\\frac{1}{r} \\log\\left(1 + p(\\exp(r(\\text{max} - \\text{min})) - 1)\\right)
```
for p ∈ [0, 1].

When r → 0, all functions reduce to the uniform distribution on [min, max].
- For r > 0: distribution is tilted towards higher values (increasing density)
- For r < 0: distribution is tilted towards lower values (decreasing density)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = ExponentiallyTilted(0.0, 1.0, 1.5);  # tilted towards later times

julia> round(cdf(d, 0.5); digits = 4)
0.3208

julia> round(mean(d); digits = 4)  # above the Uniform(0, 1) mean of 0.5
0.6206

julia> d_low = ExponentiallyTilted(0.0, 1.0, -1.5);  # towards earlier times

julia> round(mean(d_low); digits = 4)
0.3794
```

"""
struct ExponentiallyTilted{T <: Real} <:
    UnivariateDistribution{Continuous}
    "Lower bound of the distribution support."
    min::T
    "Upper bound of the distribution support."
    max::T
    "Growth rate parameter (tilting parameter)."
    r::T

    function ExponentiallyTilted{T}(min::T, max::T, r::T) where {T <: Real}
        max > min || throw(ArgumentError("max must be greater than min"))
        isfinite(min) || throw(ArgumentError("min must be finite"))
        isfinite(max) || throw(ArgumentError("max must be finite"))
        isfinite(r) || throw(ArgumentError("r must be finite"))
        return new{T}(min, max, r)
    end
end
Distributions.partype(::ExponentiallyTilted{T}) where {T} = float(T)

@doc "

Create an exponentially tilted distribution.

An exponentially tilted distribution on interval [min, max] with growth rate r.
For r > 0, the distribution is tilted towards higher values; for r < 0, towards
lower values. When r ≈ 0, it approaches a uniform distribution.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d1 = ExponentiallyTilted(0.0, 1.0, 2.0);  # exponentially increasing

julia> round(pdf(d1, 0.5); digits = 4)
0.8509

julia> d3 = ExponentiallyTilted(0.0, 1.0, 1e-10);  # nearly uniform (small r)

julia> round(pdf(d3, 0.5); digits = 4)
1.0

julia> all(x -> 0 <= x <= 1, rand(d3, 5))
true
```
"
function ExponentiallyTilted(min::Real, max::Real, r::Real)
    promoted_values = promote(float(min), float(max), float(r))
    return ExponentiallyTilted{typeof(promoted_values[1])}(promoted_values...)
end

# Parameter extraction
function params(d::ExponentiallyTilted)
    return (d.min, d.max, d.r)
end

# Support and type methods
Base.eltype(::Type{<:ExponentiallyTilted{T}}) where {T} = T
minimum(d::ExponentiallyTilted) = d.min
maximum(d::ExponentiallyTilted) = d.max
insupport(d::ExponentiallyTilted, x::Real) = d.min ≤ x ≤ d.max

# The law is written in terms of functions that are smooth at `r = 0` and do
# not overflow for a large `r`. Each switches to its Taylor series near zero,
# where the closed form cancels, so the gradient in `r` is right there too.

# log(sinh(a) / a)
function _log_sinhc(a::Real)
    if abs(a) < 0.1
        s = a^2
        return oftype(
            s, s * evalpoly(s, (1 / 6, -1 / 180, 1 / 2835, -1 / 37800))
        )
    end
    b = abs(a)
    return b + log1p(-exp(-2b)) - log(2b)
end

# log((exp(z) - 1) / z)
_log_exprel(z::Real) = z / 2 + _log_sinhc(z / 2)

# log(1 + u) / u
function _log1p_ratio(u::Real)
    abs(u) < 1.0e-2 || return log1p(u) / u
    coefs = (1.0, -1 / 2, 1 / 3, -1 / 4, 1 / 5, -1 / 6, 1 / 7, -1 / 8)
    return oftype(u, evalpoly(u, coefs))
end

# On [0, 1] with tilt `z`, the mean less 1/2 and the variance.
function _unit_mean_shift(z::Real)
    if abs(z) < 0.2
        s = z^2
        coefs = (1 / 12, -1 / 720, 1 / 30240, -1 / 1209600)
        return oftype(z, z * evalpoly(s, coefs))
    end
    return coth(z / 2) / 2 - 1 / z
end
function _unit_var(z::Real)
    if abs(z) < 0.2
        s = z^2
        coefs = (1 / 12, -1 / 240, 1 / 6048, -1 / 172800, 1 / 5322240)
        return oftype(s, evalpoly(s, coefs))
    end
    # exp(-|z|) / (1 - exp(-|z|))^2 is 1 / (2 sinh(z / 2))^2 without overflow.
    b = abs(z)
    return 1 / b^2 - exp(-b) / expm1(-b)^2
end

# On a ReverseDiff tape each of these is one node, as the tape would otherwise
# keep the choice of series or closed form.
pdf(d::ExponentiallyTilted, x::Real) = exp(logpdf(d, x))

logpdf(d::ExponentiallyTilted, x::Real) = _score(_tilted_logpdf, d, x)
function _tilted_logpdf(d, x)
    w = d.max - d.min
    lp = d.r * (x - d.min) - log(w) - _log_exprel(d.r * w)
    return insupport(d, x) ? lp : oftype(lp, -Inf)
end

cdf(d::ExponentiallyTilted, x::Real) = exp(logcdf(d, x))

logcdf(d::ExponentiallyTilted, x::Real) = _score(_tilted_logcdf, d, x)
function _tilted_logcdf(d, x)
    w = d.max - d.min
    T = float(promote_type(typeof(x), typeof(w)))
    x <= d.min && return T(-Inf)
    x >= d.max && return zero(T)
    y = x - d.min
    return min(log(y / w) + _log_exprel(d.r * y) - _log_exprel(d.r * w), 0)
end

quantile(d::ExponentiallyTilted, p::Real) = _score(_tilted_quantile, d, p)
function _tilted_quantile(d, p)
    0 <= p <= 1 || throw(ArgumentError("p must be in [0, 1]"))
    p == 1 && return d.max
    w = d.max - d.min
    z = d.r * w
    x = if z > 30
        # `exp(z)` overflows for a large `z`, so factor it out.
        d.max + log(p + (1 - p) * exp(-z)) / d.r
    else
        d.min + w * p * exp(_log_exprel(z)) * _log1p_ratio(p * expm1(z))
    end
    return clamp(x, d.min, d.max)
end

function Base.rand(rng::AbstractRNG, d::ExponentiallyTilted{T}) where {T}
    return quantile(d, T <: AbstractFloat ? rand(rng, T) : rand(rng))
end

mean(d::ExponentiallyTilted) = _score(_tilted_mean, d)
function _tilted_mean(d)
    w = d.max - d.min
    return (d.min + d.max) / 2 + w * _unit_mean_shift(d.r * w)
end

var(d::ExponentiallyTilted) = _score(_tilted_var, d)
function _tilted_var(d)
    w = d.max - d.min
    return w^2 * _unit_var(d.r * w)
end

std(d::ExponentiallyTilted) = sqrt(var(d))

median(d::ExponentiallyTilted) = quantile(d, 0.5)
