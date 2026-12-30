@doc """


Create a distribution that combines primary interval censoring, optional
truncation, and optional secondary interval censoring in the correct order.

This is a convenience function that applies the following transformations in
sequence:
1. Primary event censoring using `primary_censored(dist, primary_event)`
2. Truncation using `truncated(dist; lower=lower, upper=upper)` (if bounds are
   provided)
3. Secondary interval censoring using `interval_censored(dist, interval)` (if
   interval is provided)

The order of operations ensures mathematical correctness, particularly that
truncation occurs before secondary interval censoring.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The primary event time distribution, e.g. `Uniform(0, 1)`
  for a daily primary window.

# Keyword Arguments
- `lower`: Lower truncation bound. If `nothing`, no lower truncation is applied.
- `upper`: Upper truncation bound (e.g., observation time `D`). If `nothing`,
  no upper truncation is applied.
- `interval`: Secondary censoring interval width (e.g., daily reporting), or
  the boundaries of intervals of different lengths, as for
  [`interval_censored`](@ref). If `nothing`, no interval censoring is applied. A
  vector here is one set of boundaries for every record, and not a width for
  each.
- `method`: Primary-censoring solver method and quadrature payload; see
  [`primary_censored`](@ref). Passing a concrete method keeps the return type
  concrete when the delay parameters are runtime values.

`lower` and `upper` may also be vectors of per-record bounds (e.g. each record's
time from primary event to the end of follow-up). The result is then a product
of one law per record, so `logpdf(d, x)` scores record `i` against its own
bounds. A scalar bound is shared by every record, and two vector bounds must
have the same length.

For records that also have a delay each, broadcast a function of one record, as
in the last example. With a dot on `double_interval_censored` itself, a vector
given by keyword is not split between the records.

# Returns
A composed distribution that can be used with all standard `Distributions.jl`
methods (`rand`, `pdf`, `cdf`, etc.).
With vector bounds, a product of per-record laws (`logpdf`, `rand` and friends
act record by record).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> delay = LogNormal(1.5, 0.75);

julia> pe = Uniform(0, 1);  # daily primary event window

julia> dist1 = double_interval_censored(delay, pe);  # primary censoring only

julia> dist2 = double_interval_censored(delay, pe; upper = 10);  # truncated

julia> dist3 = double_interval_censored(delay, pe; interval = 1);  # censored

julia> dist4 = double_interval_censored(delay, pe; upper = 10, interval = 1);

julia> round(pdf(dist4, 3.0); digits = 4)  # mass of the day starting at 3
0.1801

julia> round(cdf(dist4, 7.0); digits = 4)
0.8952

julia> round(ccdf(dist4, 5.0); digits = 4)  # survival function
0.2791

julia> quantile(dist4, 0.25), quantile(dist4, 0.5), quantile(dist4, 0.95)
(2.0, 4.0, 8.0)

julia> all(s -> isinteger(s) && 0 <= s < 10, rand(dist4, 100))
true

julia> dist5 = double_interval_censored(delay, Uniform(0, 2));

julia> CensoredDistributions.get_primary_event(dist5)
Uniform distribution
Parameters:
  a = 0.0
  b = 2.0

julia> bins = [0, 1, 2, 7, 14];  # two days, then two longer intervals

julia> dist6 = double_interval_censored(delay, pe; interval = bins);

julia> print(round.(pdf.(dist6, bins); digits = 4))  # the last is 14 or later
[0.0051, 0.0704, 0.6137, 0.2399, 0.0709]

julia> ub = [12, 9, 10];

julia> dist7 = double_interval_censored(delay, pe; upper = ub, interval = 1);

julia> length(dist7)  # one law per record, each with its own bound
3

julia> round(logpdf(dist7, [4, 6, 3]); digits = 4)
-5.9091

julia> delays = LogNormal.([1.2, 1.5, 1.8], 0.75);

julia> law(delay, upper) = double_interval_censored(delay, pe; upper, interval = 1);

julia> round(sum(logpdf.(law.(delays, ub), [4, 6, 3])); digits = 4)
-6.1314
```

# Mathematical Background
This function implements the complete workflow for handling censored delay
distributions as described in [park2024estimating](@cite) and
[charniga2024best](@cite):

1. **Primary censoring**: Accounts for uncertainty in the primary event timing
2. **Truncation**: Handles observation windows and finite study periods
3. **Secondary censoring**: Models interval censoring effects (e.g., daily
   reporting)
"""
function double_interval_censored(
        dist, primary_event;
        lower::Union{Real, AbstractVector{<:Real}, Nothing} = nothing,
        upper::Union{Real, AbstractVector{<:Real}, Nothing} = nothing,
        interval::Union{Real, AbstractVector{<:Real}, Nothing} = nothing,
        method = AnalyticalSolver()
    )
    # Start with primary censoring (always applied)
    pc = primary_censored(dist, primary_event; method = method)
    return _truncate_and_censor(pc, lower, upper, interval)
end
double_interval_censored(dist; kwargs...) =
    _throw_no_window(double_interval_censored)

# Per-record bounds: one law per record, sharing the primary-censored law.
function _truncate_and_censor(pc, lower, upper, interval)
    n = _record_count(lower, upper)
    laws = map(1:n) do i
        _truncate_and_censor(
            pc, _record_bound(lower, i), _record_bound(upper, i), interval
        )
    end
    return product_distribution(laws)
end

function _truncate_and_censor(
        pc, lower::Union{Real, Nothing}, upper::Union{Real, Nothing}, interval
    )
    result = pc

    # Apply truncation if specified
    if !isnothing(lower) || !isnothing(upper)
        if !isnothing(lower) && !isnothing(upper)
            result = truncated(result, lower, upper)
        elseif !isnothing(lower)
            result = truncated(result; lower = lower)
        elseif !isnothing(upper)
            result = truncated(result; upper = upper)
        end
    end

    # Apply interval censoring if specified (must come after truncation)
    if !isnothing(interval)
        result = interval_censored(result, interval)
    end

    return result
end

# The record laws a per-record `double_interval_censored` returns.
const _RecordLaw = Union{IntervalCensored, Truncated{<:PrimaryCensored}}

# Joint log density of a per-record product law. Distributions sums the
# records through a closure over `x`, which holds the constant observations
# next to the active laws; strict Enzyme rejects that, so sum with a loop.
function logpdf(d::Product{<:Any, <:_RecordLaw}, x::AbstractVector{<:Real})
    laws = d.v
    length(x) == length(laws) || throw(
        DimensionMismatch(
            "expected $(length(laws)) observations; got $(length(x))"
        )
    )
    acc = logpdf(laws[1], x[1])
    for i in 2:length(laws)
        acc += logpdf(laws[i], x[i])
    end
    return acc
end

_record_bound(b::AbstractVector, i) = b[i]
_record_bound(b, i) = b

_record_count(lower::AbstractVector, ::Union{Real, Nothing}) = length(lower)
_record_count(::Union{Real, Nothing}, upper::AbstractVector) = length(upper)
function _record_count(lower::AbstractVector, upper::AbstractVector)
    length(lower) == length(upper) || throw(
        DimensionMismatch(
            "per-record `lower` and `upper` must have the same length; got " *
                "$(length(lower)) and $(length(upper))"
        )
    )
    return length(lower)
end
