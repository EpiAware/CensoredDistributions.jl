# --- Closed forms for an exponentially tilted primary event ------------------

# Delays with a closed-form or series tilted-window transform in
# ConvolvedDistributions.
const _TiltedClosedFormDelay = Union{
    Normal, Exponential, Gamma, Erlang, Chisq, Weibull, LogNormal, LogLogistic,
}
const _TiltedPair = Tuple{ExponentiallyTilted, _TiltedClosedFormDelay}
# ConvolvedDistributions has the exact density of any law plus a `Uniform`.
const _TiltedPairOrUniform = Union{
    _TiltedPair, Tuple{ExponentiallyTilted, Uniform},
}

# The closed forms take differences of CDFs, so they lose precision in the
# upper tail. Use them while the CDF is at most one half and quadrature above
# it. A batch of points shares its quadrature, which is faster than both.
for (f, from_cdf) in (
        (:convolved_cdf, :identity), (:convolved_logcdf, :log),
        (:convolved_ccdf, :(c -> 1 - c)),
        (:convolved_logccdf, :(c -> log1p(-c))),
    )
    @eval function ConvolvedDistributions.$f(
            d::Convolved, parts::_TiltedPairOrUniform, x::Real,
            m::AnalyticalSolver
        )
        c = _on_tilted_window(tilted_window_cdf, parts, x, m)
        c <= 0.5 && return $from_cdf(c)
        return ConvolvedDistributions.$f(d, parts, x, NumericSolver(m.solver))
    end
end
for (f, from_pdf) in ((:convolved_pdf, :identity), (:convolved_logpdf, :log))
    @eval function ConvolvedDistributions.$f(
            d::Convolved, parts::_TiltedPair, x::Real, m::AnalyticalSolver
        )
        _on_tilted_window(tilted_window_cdf, parts, x, m) <= 0.5 &&
            return $from_pdf(_on_tilted_window(tilted_window_pdf, parts, x, m))
        return ConvolvedDistributions.$f(d, parts, x, NumericSolver(m.solver))
    end
end
function _on_tilted_window(f::F, (pe, delay), x, method) where {F}
    return f(delay, pe.min, pe.max, pe.r, x; method)
end
