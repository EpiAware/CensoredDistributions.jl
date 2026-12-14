# --- Window mass of a primary-censored law ----------------------------------

@doc "

Log probability that a primary-censored observation falls in `[lower, upper)`.

Returns ``\\log P(\\text{lower} \\le X + P < \\text{upper})`` for the delay `X`
and primary event `P` of `d`. The difference is taken in log space with
`logsubexp`: from the log CDFs in the lower body, and from the log survival
functions once the window starts in the upper tail, so a far-tail window keeps
its precision. An empty window (`upper <= lower`) gives `-Inf`.

A defective delay (total mass below one) is handled: the CDF tops out at the
occurrence probability, so `upper = Inf` gives the log of the occurrence
probability minus the CDF at `lower`, the probability the event is observed at
or after `lower`. This is not `logccdf(d, lower)`, which also counts the mass
of events that never occur.

The second method builds the primary-censored law from `dist` and
`primary_event` (with the same `method` and `solver` keywords as
[`primary_censored`](@ref)); build it once with the first method's `d` to reuse
it across many windows.

# Arguments
- `d`: a primary-censored law, from [`primary_censored`](@ref).
- `dist`, `primary_event`: the delay and primary event to build one from.
- `lower`, `upper`: the window `[lower, upper)`; `upper` may be `Inf`.

# Keyword Arguments
- `method`, `solver`: passed to [`primary_censored`](@ref) by the second method.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using CensoredDistributions: censored_logmass

julia> d = primary_censored(Gamma(2.0, 1.5), Uniform(0, 1));

julia> censored_logmass(d, 2.0, 4.0) ≈ log(cdf(d, 4.0) - cdf(d, 2.0))
true

julia> censored_logmass(d, 4.0, 2.0)  # empty window
-Inf

julia> censored_logmass(d, 2.0, Inf) ≈ logccdf(d, 2.0)  # a proper delay
true
```

# See also
- [`primary_censored`](@ref): build the censored law once and reuse it
- [`primary_event_on`](@ref): re-support a primary event on a record's window
"
function censored_logmass(d::PrimaryCensored, lower::Real, upper::Real)
    # Result types follow the evaluated log-CDFs, so dual numbers in the
    # delay parameters propagate (`partype` of a wrapped law is not reliable).
    upper > lower || return oftype(logcdf(d, lower), -Inf)
    if isinf(upper)
        # P(X + P >= lower) for an event that occurs: the total mass less the
        # CDF at `lower`. For a proper law this is the survival function.
        occ = ConvolvedDistributions.occurrence_probability(d)
        # `occ` can be a plain constant for a proper law; promote it to the
        # log-CDF type so the return type does not depend on the branch.
        isinf(lower) && return log(occ) + zero(logccdf(d, lower))
        isone(occ) && return logccdf(d, lower)
        return logsubexp(logccdf(d, lower), log1p(-occ))
    end
    lcdf_lower = logcdf(d, lower)
    # In the upper tail the CDFs round to one, so difference the survival
    # functions instead (their non-occurrence mass cancels).
    if lcdf_lower > -log(2)
        return logsubexp(logccdf(d, lower), logccdf(d, upper))
    end
    return logsubexp(logcdf(d, upper), lcdf_lower)
end

function censored_logmass(
        dist, primary_event, lower::Real, upper::Real;
        method = nothing, solver = nothing
    )
    d = primary_censored(dist, primary_event; method = method, solver = solver)
    return censored_logmass(d, lower, upper)
end

# --- Re-supporting a primary event on a record's window ---------------------

@doc "

The primary event law `pe` re-supported on the window `[lower, upper]`.

Use it when each record carries its own primary window: build the
primary-censored law with `primary_event_on(pe, lower, upper)` in place of
`pe`. A `Uniform` becomes `Uniform(lower, upper)`, and an
[`ExponentiallyTilted`](@ref) keeps its growth rate on the new window. Other
primary event laws throw an `ArgumentError` until they have a rule.

# Arguments
- `pe`: the primary event law.
- `lower`, `upper`: the record's primary window.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using CensoredDistributions: primary_event_on

julia> u = primary_event_on(Uniform(0, 1), 2.0, 5.0);

julia> (minimum(u), maximum(u))
(2.0, 5.0)

julia> pe = primary_event_on(ExponentiallyTilted(0.0, 1.0, 1.5), 2.0, 3.0);

julia> (minimum(pe), maximum(pe), pe.r)
(2.0, 3.0, 1.5)
```
"
primary_event_on(::Uniform, lower::Real, upper::Real) = Uniform(lower, upper)
function primary_event_on(pe::ExponentiallyTilted, lower::Real, upper::Real)
    return ExponentiallyTilted(lower, upper, pe.r)
end
function primary_event_on(pe, lower::Real, upper::Real)
    throw(
        ArgumentError(
            "primary_event_on has no rule for a $(nameof(typeof(pe))) primary " *
                "event; supported: Uniform, ExponentiallyTilted"
        )
    )
end
