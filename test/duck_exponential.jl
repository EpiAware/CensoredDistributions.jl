# An exponential law with only the methods a delay needs, for the unit and
# gradient tests. It has no `eltype`, `partype` or `insupport`.
struct DuckExponential{T <: Real}
    rate::T
end

function Distributions.cdf(d::DuckExponential, x::Real)
    T = float(promote_type(typeof(x), typeof(d.rate)))
    return x <= 0 ? zero(T) : -expm1(-d.rate * x)
end
function Distributions.logcdf(d::DuckExponential, x::Real)
    T = float(promote_type(typeof(x), typeof(d.rate)))
    return x <= 0 ? -T(Inf) : log(-expm1(-d.rate * x))
end
function Distributions.ccdf(d::DuckExponential, x::Real)
    T = float(promote_type(typeof(x), typeof(d.rate)))
    return x <= 0 ? one(T) : exp(-d.rate * x)
end
function Distributions.logccdf(d::DuckExponential, x::Real)
    T = float(promote_type(typeof(x), typeof(d.rate)))
    return x <= 0 ? zero(T) : -d.rate * x
end
function Distributions.pdf(d::DuckExponential, x::Real)
    T = float(promote_type(typeof(x), typeof(d.rate)))
    return x < 0 ? zero(T) : d.rate * exp(-d.rate * x)
end
function Distributions.logpdf(d::DuckExponential, x::Real)
    T = float(promote_type(typeof(x), typeof(d.rate)))
    return x < 0 ? -T(Inf) : log(d.rate) - d.rate * x
end
Base.minimum(::DuckExponential) = 0.0
Base.maximum(::DuckExponential) = Inf
Distributions.params(d::DuckExponential) = (d.rate,)
Base.rand(rng::AbstractRNG, d::DuckExponential) = randexp(rng) / d.rate
