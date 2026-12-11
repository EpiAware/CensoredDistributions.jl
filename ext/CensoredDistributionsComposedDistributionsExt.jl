module CensoredDistributionsComposedDistributionsExt

# Bridges CensoredDistributions' censoring wrappers (`PrimaryCensored` and
# `IntervalCensored`) into ComposedDistributions' 0.2.0 duck-typed leaf
# protocol (`inner_dist`, `rewrap_leaf`, `node_attributes`, `from_table`,
# `has_varying`, `instantiate`, `set_extra_leaf_params`, `leaf_mean`,
# `leaf_var`, and `leaf_detail_lines`).
# Pushes outer `Uncertain`/`Shared` wrappers out on construction so the
# codec sees estimated/tied parameters cleanly, while keeping
# `PrimaryCensored.primary_event` and `method` as static leaf metadata.

import ComposedDistributions: from_table, has_varying, inner_dist, instantiate,
                              leaf_detail_lines, leaf_mean, leaf_var,
                              node_attributes, rewrap_leaf,
                              set_extra_leaf_params
using ComposedDistributions: AbstractContext, Shared, Uncertain, has_uncertain,
                             shared_tag
using CensoredDistributions: AbstractSolverMethod, GaussLegendre,
                             IntervalCensored, PrimaryCensored, get_dist,
                             interval_censored, primary_censored
import CensoredDistributions
using Statistics: mean, var

function _assert_static_primary_event(pe)
    if has_uncertain(pe) || has_varying(pe) || shared_tag(pe) !== nothing
        throw(ArgumentError(
            "PrimaryCensored with an uncertain, varying, or shared " *
            "primary_event is not supported by ComposedDistributions yet; " *
            "keep primary_event static or fix it before composing."))
    end
    return pe
end

# --- PrimaryCensored ---------------------------------------------------------

function CensoredDistributions.primary_censored(
        d::Uncertain, primary_event;
        method::Union{AbstractSolverMethod, Nothing} = nothing,
        solver = GaussLegendre(; n = 64), force_numeric = nothing)
    return Uncertain(
        primary_censored(d.template, primary_event;
            method = method, solver = solver, force_numeric = force_numeric),
        d.specs)
end

function CensoredDistributions.primary_censored(
        d::Shared{tag}, primary_event;
        method::Union{AbstractSolverMethod, Nothing} = nothing,
        solver = GaussLegendre(; n = 64), force_numeric = nothing) where {tag}
    return Shared{tag}(primary_censored(d.dist, primary_event;
        method = method, solver = solver, force_numeric = force_numeric))
end

function inner_dist(d::PrimaryCensored)
    _assert_static_primary_event(d.primary_event)
    return get_dist(d)
end

function rewrap_leaf(d::PrimaryCensored, inner)
    return PrimaryCensored(
        rewrap_leaf(get_dist(d), inner), d.primary_event, d.method)
end

set_extra_leaf_params(d::PrimaryCensored, ::NamedTuple{()}) = d
function set_extra_leaf_params(d::PrimaryCensored, vals::NamedTuple)
    return PrimaryCensored(
        set_extra_leaf_params(get_dist(d), vals), d.primary_event, d.method)
end

function has_varying(d::PrimaryCensored)
    _assert_static_primary_event(d.primary_event)
    return has_varying(get_dist(d))
end

function instantiate(d::PrimaryCensored, ctx::AbstractContext)
    _assert_static_primary_event(d.primary_event)
    return PrimaryCensored(
        instantiate(get_dist(d), ctx), d.primary_event, d.method)
end

function node_attributes(d::PrimaryCensored)
    _assert_static_primary_event(d.primary_event)
    return (; primary_event = d.primary_event, method = d.method)
end

function from_table(::Type{<:PrimaryCensored}, inner, attrs::NamedTuple)
    return PrimaryCensored(inner, attrs.primary_event, attrs.method)
end

leaf_mean(d::PrimaryCensored) = leaf_mean(get_dist(d)) + mean(d.primary_event)
leaf_var(d::PrimaryCensored) = leaf_var(get_dist(d)) + var(d.primary_event)
leaf_detail_lines(d::PrimaryCensored) = leaf_detail_lines(get_dist(d))

# --- IntervalCensored --------------------------------------------------------

function CensoredDistributions.interval_censored(d::Uncertain, interval::Real)
    return Uncertain(interval_censored(d.template, interval), d.specs)
end

function CensoredDistributions.interval_censored(
        d::Uncertain, boundaries::AbstractVector{<:Real})
    return Uncertain(interval_censored(d.template, boundaries), d.specs)
end

function CensoredDistributions.interval_censored(
        d::Shared{tag}, interval::Real) where {tag}
    return Shared{tag}(interval_censored(d.dist, interval))
end

function CensoredDistributions.interval_censored(
        d::Shared{tag}, boundaries::AbstractVector{<:Real}) where {tag}
    return Shared{tag}(interval_censored(d.dist, boundaries))
end

inner_dist(d::IntervalCensored) = get_dist(d)

function rewrap_leaf(d::IntervalCensored, inner)
    return IntervalCensored(rewrap_leaf(get_dist(d), inner), d.boundaries)
end

set_extra_leaf_params(d::IntervalCensored, ::NamedTuple{()}) = d
function set_extra_leaf_params(d::IntervalCensored, vals::NamedTuple)
    return IntervalCensored(
        set_extra_leaf_params(get_dist(d), vals), d.boundaries)
end

has_varying(d::IntervalCensored) = has_varying(get_dist(d))

function instantiate(d::IntervalCensored, ctx::AbstractContext)
    return IntervalCensored(instantiate(get_dist(d), ctx), d.boundaries)
end

node_attributes(d::IntervalCensored) = (; boundaries = d.boundaries)

function from_table(::Type{<:IntervalCensored}, inner, attrs::NamedTuple)
    return IntervalCensored(inner, attrs.boundaries)
end

leaf_mean(d::IntervalCensored) = leaf_mean(get_dist(d))
leaf_var(d::IntervalCensored) = leaf_var(get_dist(d))
leaf_detail_lines(d::IntervalCensored) = leaf_detail_lines(get_dist(d))

end
