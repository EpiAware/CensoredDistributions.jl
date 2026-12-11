"""
    _check_dist(d, name::AbstractString = "dist")

Validate that `d` is a distribution-like object rather than a scalar
`Number` or `AbstractArray`, which would otherwise pass duck-typed bounds via
`Base` or `Statistics` fallbacks.
"""
function _check_dist(d, name::AbstractString = "dist")
    if d isa Number || d isa AbstractArray
        throw(ArgumentError(
            "$name must be a distribution-like object (not $(typeof(d)))"))
    end
    return d
end

"""
    _cdf_ad_safe(d, x::Real)

Route `UnivariateDistribution` values through `EpiAwareADTools.cdf_ad_safe`
and fall back to `Distributions.cdf` for duck-typed distributions.
"""
@inline _cdf_ad_safe(d::UnivariateDistribution, x::Real) = cdf_ad_safe(d, x)
@inline _cdf_ad_safe(d, x::Real) = cdf(d, x)

"""
    _logcdf_ad_safe(d, x::Real)

Route `UnivariateDistribution` values through `EpiAwareADTools.logcdf_ad_safe`
and fall back to `Distributions.logcdf` for duck-typed distributions.
"""
@inline _logcdf_ad_safe(d::UnivariateDistribution, x::Real) = logcdf_ad_safe(d, x)
@inline _logcdf_ad_safe(d, x::Real) = logcdf(d, x)

"""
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

"""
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
    return promote_type(Float64, map(_numeric_partype, fieldtypes(T))...)
end
@inline _numeric_partype(::Type) = Float64

@inline function _struct_partype(::Type{D}) where {D}
    Ts = ntuple(i -> _numeric_partype(fieldtype(D, i)), Val(fieldcount(D)))
    return promote_type(Float64, Ts...)
end

"""
    _partype(d)

Infer the floating-point parameter element type of `d` without falling back
to `Float64` on parametric duck-typed distributions carrying dual numbers.
"""
@inline _partype(d::UnivariateDistribution) = Distributions.partype(d)
@inline function _partype(d)
    if applicable(Distributions.partype, d)
        return Distributions.partype(d)
    end
    return _struct_partype(typeof(d))
end

@inline function _has_custom_method(f, argtypes)
    owner = parentmodule(f)
    return any(m -> m.module !== owner, methods(f, argtypes))
end

"""
    _initial_mean(d)

Compute an initial location estimate for `d`, using `mean(d)` for
`UnivariateDistribution` or duck types that define a custom `mean` method, and
falling back to support bounds otherwise.
"""
@inline _initial_mean(d::UnivariateDistribution) = float(mean(d))
@inline function _initial_mean(d)
    if _has_custom_method(mean, Tuple{typeof(d)})
        return float(mean(d))
    end
    lo = float(minimum(d))
    hi = float(maximum(d))
    isfinite(lo) && isfinite(hi) && return (lo + hi) / 2
    isfinite(lo) && return lo + one(lo)
    isfinite(hi) && return hi - one(hi)
    return 0.0
end

function _bisect_quantile(d, lo::Real, hi::Real, p::Real)
    a = float(lo)
    b = float(hi)
    for _ in 1:24
        mid = (a + b) / 2
        if cdf(d, mid) < p
            a = mid
        else
            b = mid
        end
    end
    return (a + b) / 2
end

function _bracket_quantile(d, anchor::Real, step0::Real, p::Real)
    prev = float(anchor)
    step = float(step0)
    x = prev + step
    for _ in 1:64
        val = cdf(d, x)
        if step0 > 0 ? val >= p : val <= p
            return step0 > 0 ? _bisect_quantile(d, prev, x, p) :
                   _bisect_quantile(d, x, prev, p)
        end
        prev = x
        step *= 2
        x = float(anchor) + step
    end
    return x
end

"""
    _initial_quantile(d, p::Real)

Compute an initial quantile guess for `d` at probability `p`, using
`quantile(d, p)` when defined beyond `Statistics` fallback and bracketing via
`cdf(d, x)` otherwise.
"""
@inline _initial_quantile(d::UnivariateDistribution, p::Real) = float(quantile(d, p))
@inline function _initial_quantile(d, p::Real)
    if _has_custom_method(quantile, Tuple{typeof(d), typeof(p)})
        return float(quantile(d, p))
    end
    lo = float(minimum(d))
    hi = float(maximum(d))
    isfinite(lo) && isfinite(hi) && return _bisect_quantile(d, lo, hi, p)
    isfinite(lo) && return _bracket_quantile(d, lo, one(lo), p)
    isfinite(hi) && return _bracket_quantile(d, hi, -one(hi), p)
    return cdf(d, zero(lo)) < p ? _bracket_quantile(d, zero(lo), one(lo), p) :
           _bracket_quantile(d, zero(lo), -one(lo), p)
end
