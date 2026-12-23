# A ReverseDiff tape holds a score of a law as one node rather than one for each
# operation. It is cheaper, and a compiled tape chooses how to take a mass again
# at each replay. Numbers on a tape are not plain bits.
function _score(f::F, d, x) where {F}
    return _on_tape(d, x) ? forward_differentiated(f, d, x) : f(d, x)
end
function _on_tape(d, x)
    bits = isbitstype(_partype(d)) && isbitstype(eltype(x))
    return !bits && _rebuilds(d)
end

# The log density of `y` given its primary event at `p`.
_score_given(d::Latent, p, y) = _score_given(d.dist, p, y)
function _score_given(d, p, y)
    _on_tape(d, p) && return forward_differentiated(_logpdf_given, d, p, y)
    return _logpdf_given(d, p, y)
end
_logpdf_given(d, p, y) = logpdf(_conditional(d, p), y)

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
    return _rebuilt(map_params(g, d.dist), _map_ends(g, d.boundaries))
end
_map_ends(g, width::Real) = g(width)
_map_ends(g, boundaries::AbstractVector) = map(g, boundaries)
_map_ends(g, width::Integer) = width
_map_ends(g, boundaries::AbstractVector{<:Integer}) = boundaries
