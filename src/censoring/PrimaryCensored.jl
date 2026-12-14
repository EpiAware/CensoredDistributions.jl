@doc raw"""

Create a primary event censored distribution.

Models a process where a primary event occurs within a censoring window,
followed by a delay. The primary event time is not observed directly but is
known to fall within the censoring distribution's support. The observed time is
the sum of the primary event time and the delay.

# Method Selection

The distribution wraps `ConvolvedDistributions.Convolved((primary_event, dist))`
and every evaluation delegates to it.
The `method` selects the evaluation path:
- [`AnalyticalSolver`](@ref) (the default): closed forms where
  ConvolvedDistributions has one for the pair (for a `Uniform` primary event
  these include Gamma, LogNormal, Weibull, Exponential, Normal, Beta, Erlang,
  Chisq, Pareto and InverseGamma delays), falling back to quadrature
  otherwise.
- [`NumericSolver`](@ref): always uses quadrature, which may be useful for
  certain AD backends or when debugging.

Both take the quadrature payload used on the numeric path, e.g.
`NumericSolver(QuadGKJL())` with Integrals.jl loaded.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The distribution of primary event times within the window

# Keyword Arguments
- `method`: The solver method, an [`AnalyticalSolver`](@ref) or
  [`NumericSolver`](@ref). Defaults to `AnalyticalSolver(solver)`.
- `solver`: Quadrature payload for the default `AnalyticalSolver`, used when
  `method` is not given. Defaults to ConvolvedDistributions' Gauss-Legendre
  rule; pass e.g. `QuadGKJL()` (with Integrals.jl loaded) for adaptive
  accuracy. Give either `method` or `solver`, not both.

This is useful for modeling:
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
4.9909

julia> d_numeric = primary_censored(incubation, infection_window;
                                    method = NumericSolver());  # force quadrature

julia> round(cdf(d_numeric, 5.0); digits = 4)
0.5011
```

# See also
- [`PrimaryCensored`](@ref): The returned type
"""
function primary_censored(
        dist, primary_event; method = nothing, solver = nothing
    )
    return PrimaryCensored(dist, primary_event, _resolve_method(method, solver))
end

# Dispatch on the argument types so the solver type is inferred.
_resolve_method(::Nothing, ::Nothing) = AnalyticalSolver()
_resolve_method(::Nothing, solver) = AnalyticalSolver(solver)
_resolve_method(method::AbstractSolverMethod, ::Nothing) = method
function _resolve_method(method, ::Nothing)
    throw(
        ArgumentError(
            "`method` must be an AnalyticalSolver or NumericSolver, got " *
                repr(method)
        )
    )
end
function _resolve_method(method, solver)
    throw(
        ArgumentError(
            "pass either `method` or `solver` to primary_censored, not both; " *
                "give the quadrature payload to the method instead, e.g. " *
                "`method = NumericSolver(solver)`"
        )
    )
end

@doc "

Create a primary event censored distribution with keyword arguments.

This is a convenience version of `primary_censored` that uses keyword arguments
for consistency with `double_interval_censored`. The primary event distribution
defaults to `Uniform(0, 1)`.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d1 = primary_censored(LogNormal(1.5, 0.75));  # default Uniform(0, 1) primary

julia> CensoredDistributions.get_primary_event(d1)
Uniform distribution
Parameters:
  a = 0.0
  b = 1.0

julia> d2 = primary_censored(LogNormal(1.5, 0.75); primary_event = Uniform(0, 2));

julia> CensoredDistributions.get_primary_event(d2)
Uniform distribution
Parameters:
  a = 0.0
  b = 2.0
```
"
function primary_censored(
        dist; primary_event = Uniform(0, 1), method = nothing, solver = nothing
    )
    return primary_censored(
        dist, primary_event; method = method, solver = solver
    )
end

@doc raw"""

Represents the distribution of observed delays when the primary event time is
subject to censoring.

A thin wrapper over `ConvolvedDistributions.Convolved((primary_event, dist))`,
held in the `convolved` field, to which every evaluation delegates.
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
struct PrimaryCensored{D1, D2, C <: Convolved} <:
    AbstractPrimaryCensored
    "The delay distribution from primary event to observation."
    dist::D1
    "The primary event time distribution."
    primary_event::D2
    "The wrapped `ConvolvedDistributions.Convolved((primary_event, dist))`."
    convolved::C

    function PrimaryCensored(
            dist::D1, primary_event::D2,
            method::AbstractSolverMethod = AnalyticalSolver()
        ) where {D1, D2}
        _check_dist(dist, "dist")
        _check_dist(primary_event, "primary_event")
        c = Convolved((primary_event, dist); method = method)
        return new{D1, D2, typeof(c)}(dist, primary_event, c)
    end
end

params(d::PrimaryCensored) = (_params(d.dist)..., _params(d.primary_event)...)

@doc raw"""

The solver method `d` uses for evaluation.

Returns an [`AnalyticalSolver`](@ref) or a [`NumericSolver`](@ref).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> CensoredDistributions.solver_method(d) isa AnalyticalSolver
true
```
"""
solver_method(d::PrimaryCensored) = d.convolved.method

# Duck-typed components may not define `eltype`; `_dist_eltype` reads that as
# Float64 rather than `Any`.
function Base.eltype(::Type{<:PrimaryCensored{D1, D2}}) where {D1, D2}
    return promote_type(_dist_eltype(D1), _dist_eltype(D2))
end
Distributions.partype(d::PrimaryCensored) = Distributions.partype(d.convolved)

# Support, moments and evaluation delegate to the wrapped convolution.
minimum(d::PrimaryCensored) = minimum(d.convolved)
maximum(d::PrimaryCensored) = maximum(d.convolved)
insupport(d::PrimaryCensored, x::Real) = insupport(d.convolved, x)
mean(d::PrimaryCensored) = mean(d.convolved)
var(d::PrimaryCensored) = var(d.convolved)

for f in (:cdf, :logcdf, :ccdf, :logccdf, :pdf, :logpdf)
    @eval $f(d::PrimaryCensored, x::Real) = $f(d.convolved, x)
end

# Invert the delegated cdf with the shared solve (#919), seeded at the delay
# quantile shifted by the mean primary event time. A `p` outside [0, 1] or
# NaN falls through to the solve's own validation.
function quantile(d::PrimaryCensored, p::Real)
    guess = 0 <= p <= 1 ?
        _initial_quantile(d.dist, p) + _initial_mean(d.primary_event) : float(p)
    return quantile_by_optimization(d, p, [guess])
end

Base.rand(rng::AbstractRNG, d::PrimaryCensored) = rand(rng, d.convolved)

function Base.rand(rng::AbstractRNG, d::Truncated{<:PrimaryCensored})
    d0 = d.untruncated
    lower = d.lower
    upper = d.upper
    while true
        r = rand(rng, d0)
        _in_closed_interval(r, lower, upper) && return r
    end
    return
end

sampler(d::PrimaryCensored) = d
