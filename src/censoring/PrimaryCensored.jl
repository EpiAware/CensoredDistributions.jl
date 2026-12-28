# Eight nodes per panel keep the error below 1e-7, and cost less than
# ConvolvedDistributions' own default.
const _DEFAULT_SOLVER = AnalyticalSolver(GaussLegendre(; n = 8))

@doc raw"""

Create a primary event censored distribution.

Models a process where a primary event occurs within a censoring window,
followed by a delay. The primary event time is not observed directly but is
known to fall within the censoring distribution's support. The observed time is
the sum of the primary event time and the delay.

# Method Selection

The distribution wraps `ConvolvedDistributions.Convolved((primary_event, dist))`
and every evaluation delegates to it.
The `method` keyword selects the evaluation path and carries the quadrature
payload, exactly as in ConvolvedDistributions (import the solver types from
there):
- `AnalyticalSolver(payload)` (the default): closed forms where
  ConvolvedDistributions has one for the pair (for a `Uniform` primary event
  these include Gamma, LogNormal, Weibull, Exponential, Normal, Beta, Erlang,
  Chisq, Pareto and InverseGamma delays), falling back to quadrature
  otherwise.
- `NumericSolver(payload)`: always uses quadrature, which may be useful for
  certain AD backends or when debugging.

The payload is the quadrature rule. The default is `GaussLegendre(; n = 8)`,
eight nodes per panel, which keeps the error below 1e-7. Pass another for more
nodes or adaptive accuracy, such as
`method = NumericSolver(GaussLegendre(; n = 32))`, or `QuadGKJL()` with
Integrals.jl loaded. A `MixtureModel` delay is evaluated one component at a
time.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The distribution of primary event times within the window

# Keyword Arguments
- `method`: The solver method and its quadrature payload (see above). Defaults
  to `AnalyticalSolver(GaussLegendre(; n = 8))`.

This is useful for modelling:
- Infection-to-symptom onset times when infection time is uncertain
- Exposure-to-outcome delays with uncertain exposure timing
- Any process where the initiating event time has uncertainty

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> incubation = LogNormal(1.5, 0.75);  # delay distribution

julia> infection_window = Uniform(0, 1);  # daily infection window

julia> d = primary_censored(incubation, infection_window);

julia> round(pdf(d, 2.0); digits = 4)  # density at 2 days
0.1183

julia> round(cdf(d, 5.0); digits = 4)  # probability by 5 days
0.5011

julia> round(quantile(d, 0.5); digits = 4)  # median
4.991

julia> using ConvolvedDistributions: NumericSolver

julia> d_numeric = primary_censored(incubation, infection_window;
                                    method = NumericSolver());

julia> round(cdf(d_numeric, 5.0); digits = 4)
0.5011
```

# See also
- [`PrimaryCensored`](@ref): The returned type
"""
function primary_censored(dist, primary_event; method = _DEFAULT_SOLVER)
    method isa AbstractSolverMethod || throw(
        ArgumentError(
            "`method` must be a ConvolvedDistributions solver method (e.g. " *
                "AnalyticalSolver or NumericSolver), got " * repr(method)
        )
    )
    return PrimaryCensored(dist, primary_event, method)
end

@doc raw"""

Represents the distribution of observed delays when the primary event time is
subject to censoring.

Every evaluation delegates to
`ConvolvedDistributions.Convolved((primary_event, dist), method)`.
Keeping a dedicated type lets other packages dispatch on a primary-censored
delay, and keeps the delay and primary event readable through
[`get_dist`](@ref) and [`get_primary_event`](@ref).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(Gamma(2.0, 1.5), Uniform(0, 1));

julia> d isa CensoredDistributions.PrimaryCensored
true

julia> get_dist(d)
Gamma distribution
Parameters:
  α = 2.0
  θ = 1.5

julia> round(cdf(d, 3.0); digits = 4)
0.494
```

# See also
- [`primary_censored`](@ref): Constructor function
"""
struct PrimaryCensored{D1, D2, M <: AbstractSolverMethod} <:
    AbstractPrimaryCensored
    "The delay distribution from primary event to observation."
    dist::D1
    "The primary event time distribution."
    primary_event::D2
    "The ConvolvedDistributions solver method used for evaluation."
    method::M

    function PrimaryCensored(
            dist::D1, primary_event::D2,
            method::M = _DEFAULT_SOLVER
        ) where {D1, D2, M <: AbstractSolverMethod}
        _check_dist(dist, "dist")
        _check_dist(primary_event, "primary_event")
        # `convolved` refuses a discrete law it would integrate past. Checking
        # the types first keeps that check out of the gradient of other laws.
        if _is_discrete(dist) || _is_discrete(primary_event)
            convolved((primary_event, dist); method = method)
        end
        return new{D1, D2, M}(dist, primary_event, method)
    end
end

_convolved(d::PrimaryCensored) = Convolved((d.primary_event, d.dist), d.method)

params(d::PrimaryCensored) = (_params(d.dist)..., _params(d.primary_event)...)

@doc raw"""

The solver method `d` uses for evaluation.

Returns a ConvolvedDistributions solver method, e.g. `AnalyticalSolver` or
`NumericSolver`.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using ConvolvedDistributions: AnalyticalSolver

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> CensoredDistributions.solver_method(d) isa AnalyticalSolver
true
```
"""
solver_method(d::PrimaryCensored) = d.method

# Duck-typed components may not define `eltype`; `_dist_eltype` reads that as
# Float64 rather than `Any`.
function Base.eltype(::Type{<:PrimaryCensored{D1, D2}}) where {D1, D2}
    return promote_type(_dist_eltype(D1), _dist_eltype(D2))
end
function Distributions.partype(d::PrimaryCensored)
    return promote_type(_held_partype(d.dist), _partype(d.primary_event))
end

# Support, moments and evaluation delegate to the convolution.
minimum(d::PrimaryCensored) = minimum(_convolved(d))
maximum(d::PrimaryCensored) = maximum(_convolved(d))
insupport(d::PrimaryCensored, x::Real) = insupport(_convolved(d), x)
mean(d::PrimaryCensored) = mean(_convolved(d))
var(d::PrimaryCensored) = var(_convolved(d))

for f in (:cdf, :logcdf, :ccdf, :logccdf, :pdf, :logpdf)
    @eval $f(d::PrimaryCensored, x::Real) = $f(_convolved(d), x)
end
for f in (:mass, :logmass)
    @eval $f(d::PrimaryCensored, from::Real, to::Real) =
        $f(_convolved(d), from, to)
end

# A mixture delay is the same mixture of its censored components. Evaluated one
# at a time they keep their closed forms, and quadrature cannot miss a narrow
# one.
const _MixturePrimaryCensored = PrimaryCensored{<:UnivariateMixture}

# The censored component is built behind this call, where its type is known.
# With runtime activity, Enzyme differentiates a law built from parts of unknown
# type wrongly when one of them holds nothing fitted.
function _of_component(f::F, d, k, x::Vararg{Real, N}) where {F, N}
    return _of_censored(
        f, component(d.dist, k), d.primary_event, d.method, x...
    )
end
function _of_censored(
        f::F, delay, primary_event, method, x::Vararg{Real, N}
    ) where {F, N}
    return f(Convolved((primary_event, delay), method), x...)
end

for f in (:cdf, :ccdf, :pdf)
    @eval $f(d::_MixturePrimaryCensored, x::Real) = _over_components($f, d, x)
end
function mass(d::_MixturePrimaryCensored, from::Real, to::Real)
    return _over_components(mass, d, from, to)
end
function _over_components(f::F, d, x::Vararg{Real, N}) where {F, N}
    p = probs(d.dist)
    total = p[1] * _of_component(f, d, 1, x...)
    for k in 2:length(p)
        total += p[k] * _of_component(f, d, k, x...)
    end
    return total
end

for f in (:logcdf, :logccdf, :logpdf)
    @eval function $f(d::_MixturePrimaryCensored, x::Real)
        return _log_over_components($f, d, x)
    end
end
function logmass(d::_MixturePrimaryCensored, from::Real, to::Real)
    return _log_over_components(logmass, d, from, to)
end
function _log_over_components(f::F, d, x::Vararg{Real, N}) where {F, N}
    _on_tape(d, x...) &&
        return forward_differentiated(_add_components, d, f, x...)
    return _add_components(d, f, x...)
end
# In a function of its own, as Enzyme cannot compile a call that comes back to
# itself through a node. A tape would keep the choice of components made here.
function _add_components(d, f::F, x::Vararg{Real, N}) where {F, N}
    p = probs(d.dist)
    total = float(_partype(d))(-Inf)
    for k in eachindex(p)
        # The density of a component that cannot give `x` has a `NaN` gradient
        # in reverse mode, so it is not evaluated.
        f === logpdf && !_of_component(insupport, d, k, x...) && continue
        term = log(p[k]) + _of_component(f, d, k, x...)
        primal(term) == -Inf && continue
        total = primal(total) == -Inf ? term : logaddexp(total, term)
    end
    return total
end

quantile(d::PrimaryCensored, p::Real) = quantile(_convolved(d), p)
# The search uses the `cdf` above, which cannot miss a narrow component.
function quantile(d::_MixturePrimaryCensored, p::Real)
    0 < p < 1 || return cdf_bracket_quantile(d, p)
    return _score(_solved_quantile, d, p)
end

Base.rand(rng::AbstractRNG, d::PrimaryCensored) = rand(rng, _convolved(d))

# Distributions takes the mass above a lower bound as one minus the CDF there,
# which rounds to zero for a bound far in the upper tail. The survival function
# and `logmass` do not.
truncated(d::PrimaryCensored, l::Real, u::Nothing) = _truncate_above(d, l, u)
function truncated(d::PrimaryCensored, l::T, u::T) where {T <: Real}
    return _truncate_above(d, l, u)
end
function _truncate_above(d, l, u)
    u === nothing || l <= u || throw(
        ArgumentError(
            "the lower bound must not be above the upper bound, got $l and $u"
        )
    )
    log_below = logcdf_ad_safe(d, l)
    top, log_kept = u === nothing ?
        (one(log_below), logccdf_ad_safe(d, l)) :
        (cdf_ad_safe(d, u), logmass(d, l, u))
    fields = (log_below, exp(log_below), top, exp(log_kept), log_kept)
    u === nothing || return Truncated(d, promote(l, u, fields...)...)
    bound, rest... = promote(l, fields...)
    return Truncated(d, bound, nothing, rest...)
end

# A truncation that keeps none of the law's mass makes every value impossible.
# Dividing by that mass would give an infinite or `NaN` density. A mass that is
# itself `NaN` is passed on. Each method is one node on a ReverseDiff tape,
# which would otherwise keep the choices made here.
function logpdf(d::Truncated{<:PrimaryCensored}, x::Real)
    return _score(_kept_logpdf, d, x)
end
function _kept_logpdf(d, x)
    lp = logpdf(d.untruncated, x) - d.logtp
    possible = !_massless(d) && _accept_truncated_draw(x, d.lower, d.upper)
    return possible ? lp : oftype(lp, -Inf)
end
pdf(d::Truncated{<:PrimaryCensored}, x::Real) = exp(logpdf(d, x))

# Shares of the kept mass. Distributions differences the CDF, which has rounded
# to one far in the tail.
cdf(d::Truncated{<:PrimaryCensored}, x::Real) = _score(_kept_cdf, d, x)
function _kept_cdf(d, x)
    side = _side_of_bounds(d, x)
    side < 0 && return zero(d.tp)
    side > 0 && return one(d.tp)
    return _share_between(d, oftype(float(x), -Inf), x)
end
function logcdf(d::Truncated{<:PrimaryCensored}, x::Real)
    return _score(_kept_logcdf, d, x)
end
function _kept_logcdf(d, x)
    side = _side_of_bounds(d, x)
    side < 0 && return oftype(d.logtp, -Inf)
    side > 0 && return zero(d.logtp)
    return _log_mass_below(d, x)
end
function logccdf(d::Truncated{<:PrimaryCensored}, x::Real)
    return _score(_kept_logccdf, d, x)
end
function _kept_logccdf(d, x)
    side = _side_of_bounds(d, x)
    side < 0 && return zero(d.logtp)
    side > 0 && return oftype(d.logtp, -Inf)
    return _log_mass_above(d, x)
end
ccdf(d::Truncated{<:PrimaryCensored}, x::Real) = exp(logccdf(d, x))

# Minus one at or below the lower end of the support and one at or above the
# upper end, where the values are constant, and zero between them.
_side_of_bounds(d, x) = x <= minimum(d) ? -1 : x >= maximum(d) ? 1 : 0

function Base.rand(rng::AbstractRNG, d::Truncated{<:PrimaryCensored})
    d.logtp > -Inf || throw(
        ArgumentError(
            "cannot draw from a law truncated to a range with no mass, " *
                "or whose mass is `NaN`"
        )
    )
    d0 = d.untruncated
    lower = d.lower
    upper = d.upper
    # A defective law with no upper bound also keeps its `missing` draws, which
    # have no time to solve for.
    proper = upper !== nothing ||
        ConvolvedDistributions.occurrence_probability(d0) >= 1
    if proper && d.logtp < log(_REJECTION_MASS)
        return _solve_truncated_draw(rng, d)
    end
    r = rand(rng, d0)
    while !_accept_truncated_draw(r, lower, upper)
        r = rand(rng, d0)
    end
    return r
end

# Below this kept mass, solving for a draw takes less time than drawing from the
# whole law until one lands inside the bounds.
const _REJECTION_MASS = 1.0e-3

# Invert the log CDF, or above the median the log survival function, at a
# uniform share of the kept mass.
function _solve_truncated_draw(rng::AbstractRNG, d::Truncated)
    log_share = -randexp(rng)
    return _kept_quantile(d, log_share, log_share)
end
# The value with these shares of the kept mass below and above it, by the tail
# that keeps its digits.
function _kept_quantile(d::Truncated, log_below, log_above)
    d0 = d.untruncated
    x = if d.lcdf > 0.5
        beyond = d.upper === nothing ? -Inf : logccdf(d0, d.upper)
        target = logaddexp(beyond, d.logtp + log_above)
        cdf_bracket_quantile(d0, target; tail = :logccdf)
    else
        target = logaddexp(d.loglcdf, d.logtp + log_below)
        cdf_bracket_quantile(d0, target; tail = :logcdf)
    end
    return clamp(x, minimum(d), maximum(d))
end
function quantile(d::Truncated{<:PrimaryCensored}, p::Real)
    0 <= p <= 1 ||
        throw(ArgumentError("quantile requires p in [0, 1]; got $(p)"))
    p == 0 && return minimum(d)
    p == 1 && return maximum(d)
    return _score(_solved_quantile, d, p)
end
# The search has no derivative, so the root is given those of the `cdf` there.
function _solved_quantile(d, p)
    x, density = _quantile_and_density(map_params(primal, d), primal(p))
    return ConvolvedDistributions.root_with_derivatives(
        _level_miss, x, density, d, p
    )
end
_level_miss(x, d, p) = p - cdf(d, x)
function _quantile_and_density(d, p)
    x = float(_kept_quantile(d, log(p), log1p(-p)))
    return x, max(pdf(d, x), floatmin(x))
end
# A mixture, whose own `quantile` is the search alone.
function _quantile_and_density(d::_MixturePrimaryCensored, p)
    x = float(cdf_bracket_quantile(d, p))
    return x, max(pdf(d, x), floatmin(x))
end

# A defective delay draws `missing` when the event never occurs: above any
# finite upper bound, and kept when there is none.
_accept_truncated_draw(::Missing, lower, upper) = upper === nothing
_accept_truncated_draw(r, lower, upper) = _in_closed_interval(r, lower, upper)

# Batches of draws, typed from the single draw so a defective delay's `missing`
# fits (see `_rand_batch`).
function Base.rand(rng::AbstractRNG, d::PrimaryCensored, n::Int)
    return _rand_batch(rng, d, n)
end
function Base.rand(rng::AbstractRNG, d::Truncated{<:PrimaryCensored}, n::Int)
    return _rand_batch(rng, d, n)
end

# The total mass is the delay's (the primary event is a proper law): one, or
# the occurrence probability of a defective delay.
function ConvolvedDistributions.occurrence_probability(d::PrimaryCensored)
    return ConvolvedDistributions.occurrence_probability(_convolved(d))
end

# A mixture delay is the mixture of its censored parts, so that a sum with this
# law takes each part by itself and cannot miss a narrow one.
function ConvolvedDistributions.mixture_parts(d::PrimaryCensored)
    return map(ConvolvedDistributions.mixture_parts(d.dist)) do (weight, delay)
        (weight, PrimaryCensored(delay, d.primary_event, d.method))
    end
end

# The density has a corner where an end or a break of the delay meets one of the
# primary event, such as the end of a uniform window. A quadrature over the law
# ends a panel at each.
function ConvolvedDistributions.density_breaks(d::PrimaryCensored)
    places(c) = (
        minimum(c), maximum(c), ConvolvedDistributions.density_breaks(c)...,
    )
    sums = [x + p for x in places(d.dist), p in places(d.primary_event)]
    return filter(isfinite ∘ primal, vec(sums))
end

sampler(d::PrimaryCensored) = d
