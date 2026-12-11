module CensoredDistributionsComposableRecurrencesExt

# Bridges CensoredDistributions' explicit censoring schemes into
# ComposableRecurrences' `delay_masses(d, lags; width = 1)` contract:
# regular `IntervalCensored` delays emit their censored PMF on lags
# `0..(lags - 1)`, while continuous `PrimaryCensored` delays throw with
# guidance to add a secondary interval censoring step first.

import ComposableRecurrences: delay_masses
using CensoredDistributions: IntervalCensored, PrimaryCensored,
                             _check_regular_intervals, _grid_pmf,
                             interval_width
using Distributions: Truncated

@doc "

Return the discretised delay masses of a regular-grid [`IntervalCensored`](@ref)
distribution on lags `0` to `lags - 1`.

`IntervalCensored` already fixes its interval width when constructed, so `width`
(default `1`) must equal `interval_width(d)`. Arbitrary-boundary distributions
are rejected.

# See also
- [`double_interval_censored`](@ref): build a double interval-censored delay
- [`interval_censored`](@ref): build a regular-grid interval-censored delay
"
function delay_masses(d::IntervalCensored, lags; width = 1)
    _check_regular_intervals(d,
        "delay_masses needs a regular-grid interval-censored delay, but got " *
        "arbitrary interval boundaries. Use a regular interval instead " *
        "(e.g. interval_censored(dist, w) or double_interval_censored(dist; " *
        "interval = w)).")
    expected = interval_width(d)
    (width isa Real && width == expected) || throw(ArgumentError(
        "IntervalCensored already fixes its bin width ($(repr(expected))) " *
        "at censoring time, so delay_masses requires width == " *
        "interval_width(d) (got width = $(repr(width))). Pass " *
        "`width = $(repr(expected))` or set `interval = $(repr(width))` " *
        "when building the delay."))
    return _grid_pmf(d, lags)
end

@doc "

Reject a continuous [`PrimaryCensored`](@ref) or `Truncated{<:PrimaryCensored}`
delay in `delay_masses`.

Both are still continuous without a secondary discretisation step, so this
throws an `ArgumentError` directing the caller to add an explicit interval
censoring step first, such as `double_interval_censored(dist; interval = w)`.

# See also
- [`double_interval_censored`](@ref): add interval-binned secondary censoring
- [`interval_censored`](@ref): regular-grid discretisation
"
function delay_masses(
        d::Union{PrimaryCensored, Truncated{<:PrimaryCensored}}, lags;
        kwargs...)
    throw(ArgumentError(
        "delay_masses needs a discretised (regular-grid) delay, but got " *
        "a continuous $(typeof(d).name.name) distribution. Add a secondary " *
        "interval censoring step first, e.g. double_interval_censored(dist; " *
        "interval = w) or interval_censored(primary_censored(dist, " *
        "primary_event), w)."))
end

end
