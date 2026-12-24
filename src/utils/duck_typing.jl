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

@inline _numeric_partype(::Type{T}) where {T <: Number} = float(T)
@inline function _numeric_partype(::Type{A}) where {A <: AbstractArray}
    return _numeric_partype(eltype(A))
end
@inline function _numeric_partype(::Type{T}) where {T <: Tuple}
    Ts = map(_numeric_partype, fieldtypes(T))
    return isempty(Ts) ? Union{} : promote_type(Ts...)
end
# An integer field, such as an Erlang shape, does not set the precision.
@inline _numeric_partype(::Type{<:Integer}) = Union{}
@inline _numeric_partype(::Type{<:Function}) = Union{}
# A law or operation held in a field, whose own fields may carry the parameters.
@inline function _numeric_partype(::Type{D}) where {D}
    isconcretetype(D) && isstructtype(D) || return Union{}
    return _field_partype(D)
end

@inline function _field_partype(::Type{D}) where {D}
    Ts = ntuple(i -> _numeric_partype(fieldtype(D, i)), Val(fieldcount(D)))
    return isempty(Ts) ? Union{} : promote_type(Ts...)
end
# Inference gives up partway through a deeply nested type, and strict Enzyme
# rejects the result, so the compiler is told it can evaluate this for a type.
Base.@assume_effects :foldable function _struct_partype(::Type{D}) where {D}
    T = _field_partype(D)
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
@inline _partype(d::UnivariateMixture) = _held_partype(d)

# The number type that everything `d` holds promotes to. A law that wraps
# another may not define `partype`, whose fallback is `Float64`, so read it from
# the fields. A mixture of different families stores its components without
# their parameter types, so there only the values can say.
@inline _held_partype(d) = _struct_partype(typeof(d))
@inline function _held_partype(d::UnivariateMixture)
    T = _struct_partype(typeof(d))
    isconcretetype(eltype(typeof(components(d)))) && return T
    return mapreduce(_held_partype, promote_type, components(d); init = T)
end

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
