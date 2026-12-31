@doc "

The primary event law `pe` re-supported on the window `[lower, upper]`.

Use it when each record carries its own primary window: build the
primary-censored law with `primary_event_on(pe, lower, upper)` in place of
`pe`. A `Uniform` becomes `Uniform(lower, upper)`, and an `ExponentiallyTilted`
from ConvolvedDistributions keeps its growth rate on the new window. Other
primary event laws throw an `ArgumentError`.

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

julia> using ConvolvedDistributions: ExponentiallyTilted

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
            "primary_event_on has no rule for a " *
                "$(nameof(typeof(pe))) primary event; supported: Uniform, " *
                "ExponentiallyTilted"
        )
    )
end
