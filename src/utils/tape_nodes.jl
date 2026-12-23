# A ReverseDiff tape holds a score of a law as one node rather than one for each
# operation. It is cheaper, and a compiled tape chooses how to take a mass again
# at each replay. Numbers on a tape are not plain bits.
function _score(f::F, d, x) where {F}
    bits = isbitstype(_partype(d)) && isbitstype(eltype(x))
    (bits || !_rebuilds(d)) && return f(d, x)
    return forward_differentiated(f, d, x)
end

# The laws `map_params` can rebuild. Another package's may have no method.
_rebuilds(::D) where {D} = Base.typename(D).module === Distributions
_rebuilds(::ExponentiallyTilted) = true
_rebuilds(d::Truncated) = _rebuilds(d.untruncated)
_rebuilds(d::PrimaryCensored) =
    _rebuilds(d.dist) && _rebuilds(d.primary_event)
_rebuilds(d::IntervalCensored) = _rebuilds(d.dist)

function EpiAwareADTools.map_params(g::G, d::PrimaryCensored) where {G}
    return PrimaryCensored(
        map_params(g, d.dist), map_params(g, d.primary_event), d.method
    )
end
function EpiAwareADTools.map_params(g::G, d::IntervalCensored) where {G}
    return IntervalCensored(map_params(g, d.dist), _map_ends(g, d.boundaries))
end
_map_ends(g, width::Real) = g(width)
_map_ends(g, boundaries::AbstractVector) = map(g, boundaries)
_map_ends(g, width::Integer) = width
_map_ends(g, boundaries::AbstractVector{<:Integer}) = boundaries
