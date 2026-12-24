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

# Each function takes the closed form where that is accurate and quadrature
# elsewhere. A batch of points shares its quadrature, which is faster than both.
for (f, window) in (
        (:convolved_cdf, tilted_window_cdf),
        (:convolved_logcdf, tilted_window_logcdf),
        (:convolved_ccdf, tilted_window_ccdf),
    )
    @eval function ConvolvedDistributions.$f(
            ::Convolved, parts::_TiltedPairOrUniform, x::Real,
            m::AnalyticalSolver
        )
        return _on_tilted_window($window, parts, x, m)
    end
end
function ConvolvedDistributions.convolved_pdf(
        ::Convolved, parts::_TiltedPair, x::Real, m::AnalyticalSolver
    )
    return _on_tilted_window(tilted_window_pdf, parts, x, m)
end
# A value that underflows still has a log, from quadrature.
for (f, plain, parts) in (
        (:convolved_logccdf, :convolved_ccdf, :_TiltedPairOrUniform),
        (:convolved_logpdf, :convolved_pdf, :_TiltedPair),
    )
    @eval function ConvolvedDistributions.$f(
            d::Convolved, parts::$parts, x::Real, m::AnalyticalSolver
        )
        p = ConvolvedDistributions.$plain(d, parts, x, m)
        primal(p) > floatmin(float(typeof(primal(p)))) && return log(p)
        return ConvolvedDistributions.$f(d, parts, x, NumericSolver(m.solver))
    end
end
function _on_tilted_window(f::F, (pe, delay), x, method) where {F}
    return f(delay, pe.min, pe.max, pe.r, x; method)
end
