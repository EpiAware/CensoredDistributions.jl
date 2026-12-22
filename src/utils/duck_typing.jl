@doc """
    _check_dist(d, name::AbstractString = "dist")

Validate that `d` is a distribution-like object rather than a scalar
`Number` or `AbstractArray`, which would otherwise pass duck-typed bounds via
`Base` or `Statistics` fallbacks.
"""
function _check_dist(d, name::AbstractString = "dist")
    if d isa Number || d isa AbstractArray
        throw(
            ArgumentError(
                "$name must be a distribution-like object (not $(typeof(d)))"
            )
        )
    end
    return d
end

@doc """
    _cdf_ad_safe(d, x::Real)

Route `UnivariateDistribution` values through `EpiAwareADTools.cdf_ad_safe`
and fall back to `Distributions.cdf` for duck-typed distributions.
"""
@inline _cdf_ad_safe(d::UnivariateDistribution, x::Real) = cdf_ad_safe(d, x)
@inline _cdf_ad_safe(d, x::Real) = cdf(d, x)

@doc """
    _ccdf_ad_safe(d, x::Real)

Route `UnivariateDistribution` values through `EpiAwareADTools.ccdf_ad_safe`
and fall back to `Distributions.ccdf` for duck-typed distributions.
"""
@inline _ccdf_ad_safe(d::UnivariateDistribution, x::Real) = ccdf_ad_safe(d, x)
@inline _ccdf_ad_safe(d, x::Real) = ccdf(d, x)

@doc """
    _logcdf_ad_safe(d, x::Real)

Route `UnivariateDistribution` values through `EpiAwareADTools.logcdf_ad_safe`
and fall back to `Distributions.logcdf` for duck-typed distributions.
"""
@inline function _logcdf_ad_safe(d::UnivariateDistribution, x::Real)
    return logcdf_ad_safe(d, x)
end
@inline _logcdf_ad_safe(d, x::Real) = logcdf(d, x)

@doc """
    _logccdf_ad_safe(d, x::Real)

Route `UnivariateDistribution` values through `EpiAwareADTools.logccdf_ad_safe`
and fall back to `Distributions.logccdf` for duck-typed distributions.
"""
@inline function _logccdf_ad_safe(d::UnivariateDistribution, x::Real)
    return logccdf_ad_safe(d, x)
end
@inline _logccdf_ad_safe(d, x::Real) = logccdf(d, x)

# A count truncated from below. Distributions gives it a survival of one at
# the lower bound, although it can equal that bound.
const _TruncatedCount = Truncated{<:DiscreteUnivariateDistribution}

@inline _ccdf_ad_safe(d::_TruncatedCount, x::Real) = exp(_logccdf_ad_safe(d, x))

# Whether every value of a law truncated from below is above `x`.
_all_above(d::Truncated, x) = x <= d.lower
_all_above(d::_TruncatedCount, x) = x < d.lower

# Distributions takes `log1p(-ucdf)` for the mass above the upper bound, whose
# gradient is `NaN` once that CDF rounds to one, so use the log survival there.
function _logccdf_ad_safe(d::Truncated, x::Real)
    above = _logccdf_ad_safe(d.untruncated, x)
    d.lower !== nothing && _all_above(d, x) && return zero(above)
    d.upper === nothing && return above - d.logtp
    beyond = _logccdf_ad_safe(d.untruncated, d.upper)
    (x >= d.upper || above <= beyond) && return oftype(above, -Inf)
    isinf(beyond) && return above - d.logtp
    return logsubexp(above, beyond) - d.logtp
end

@doc """
    _insupport(d, x::Real)

Check whether `x` is in the support of `d`, falling back to
`minimum(d) <= x <= maximum(d)` when a duck-typed distribution omits
`Distributions.insupport`.
"""
@inline _insupport(d::UnivariateDistribution, x::Real) = insupport(d, x)
@inline function _insupport(d, x::Real)
    if applicable(insupport, d, x)
        return insupport(d, x)
    end
    return minimum(d) <= x <= maximum(d)
end

@doc """
    _dist_eltype(::Type{D}) where {D}

Return `eltype(D)` when defined specifically, mapping `Any` (default for
minimal duck types) to `Float64`.
"""
@inline function _dist_eltype(::Type{D}) where {D}
    T = eltype(D)
    return T === Any ? Float64 : T
end

@inline _numeric_partype(::Type{T}) where {T <: Real} = float(T)
@inline function _numeric_partype(::Type{A}) where {A <: AbstractArray}
    return _numeric_partype(eltype(A))
end
@inline function _numeric_partype(::Type{T}) where {T <: Tuple}
    Ts = map(_numeric_partype, fieldtypes(T))
    return isempty(Ts) ? Union{} : promote_type(Ts...)
end
@inline _numeric_partype(::Type) = Union{}

@inline function _struct_partype(::Type{D}) where {D}
    Ts = ntuple(i -> _numeric_partype(fieldtype(D, i)), Val(fieldcount(D)))
    T = isempty(Ts) ? Union{} : promote_type(Ts...)
    return T === Union{} ? Float64 : T
end

@doc """
    _partype(d)

Infer the floating-point parameter element type of `d` without falling back
to `Float64` on parametric duck-typed distributions carrying `Float32` or dual
numbers.
"""
@inline _partype(d::Distribution) = Distributions.partype(d)
@inline _partype(d) = _struct_partype(typeof(d))

@doc """
    _params(d)

Return `Distributions.params(d)`, or `()` for zero-field duck types that do not
define `params`.
"""
@inline _params(d::Distribution) = params(d)
@inline function _params(d::D) where {D}
    fieldcount(D) == 0 && return ()
    return params(d)
end

@doc """
    _initial_mean(d)

Compute an initial location estimate for `d`, using `mean(d)` for
`UnivariateDistribution` and support bounds otherwise.
"""
@inline _initial_mean(d::UnivariateDistribution) = float(mean(d))
@inline function _initial_mean(d)
    lo = float(minimum(d))
    hi = float(maximum(d))
    isfinite(lo) && isfinite(hi) && return (lo + hi) / 2
    isfinite(lo) && return lo + one(lo)
    isfinite(hi) && return hi - one(hi)
    return 0.0
end

@doc """
    _initial_quantile(d, p::Real)

Compute an initial quantile guess for `d` at probability `p`, using
`quantile(d, p)` for `UnivariateDistribution` and
`ConvolvedDistributions.cdf_bracket_quantile` otherwise.
"""
@inline function _initial_quantile(d::UnivariateDistribution, p::Real)
    return float(quantile(d, p))
end
@inline _initial_quantile(d, p::Real) = cdf_bracket_quantile(d, p)

# `n` draws of `d`, typed from a single draw: `Float64` for a proper law, and
# `Union{Missing, Float64}` when a defective law can draw `missing`.
function _rand_batch(rng::AbstractRNG, d, n::Int)
    T = Base.promote_op(rand, typeof(rng), typeof(d))
    T = isconcretetype(T) || T isa Union ? T : eltype(d)
    out = Vector{T}(undef, n)
    for i in eachindex(out)
        out[i] = rand(rng, d)
    end
    return out
end
