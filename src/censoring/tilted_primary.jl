# --- Closed forms for an exponentially tilted primary event ------------------

# Delays with a closed-form or series tilted-window transform in
# ConvolvedDistributions.
const _TiltedClosedFormDelay = Union{
    Normal, Exponential, Uniform, Gamma, Erlang, Chisq, Weibull, LogNormal,
    LogLogistic,
}

const _TiltedPrimaryCensored = PrimaryCensored{
    <:_TiltedClosedFormDelay, <:ExponentiallyTilted,
    <:Convolved{<:Any, <:AnalyticalSolver},
}

# The closed forms take differences of CDFs, so they lose precision in the
# upper tail. Use them while the CDF is at most one half and fall back to the
# wrapped convolution, whose survival function is accurate, above it.
function _tilted_closed_cdf(d::_TiltedPrimaryCensored, x::Real)
    pe = d.primary_event
    return tilted_window_cdf(
        d.dist, pe.min, pe.max, pe.r, x; method = d.convolved.method
    )
end

function cdf(d::_TiltedPrimaryCensored, x::Real)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return c
    return cdf(d.convolved, x)
end

function logcdf(d::_TiltedPrimaryCensored, x::Real)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return log(c)
    return logcdf(d.convolved, x)
end

function ccdf(d::_TiltedPrimaryCensored, x::Real)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return 1 - c
    return ccdf(d.convolved, x)
end

function logccdf(d::_TiltedPrimaryCensored, x::Real)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return log1p(-c)
    return logccdf(d.convolved, x)
end

function pdf(d::_TiltedPrimaryCensored, x::Real)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return _tilted_closed_pdf(d, x)
    return pdf(d.convolved, x)
end

function logpdf(d::_TiltedPrimaryCensored, x::Real)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return log(_tilted_closed_pdf(d, x))
    return logpdf(d.convolved, x)
end

function _tilted_closed_pdf(d::_TiltedPrimaryCensored, x::Real)
    pe = d.primary_event
    return tilted_window_pdf(
        d.dist, pe.min, pe.max, pe.r, x; method = d.convolved.method
    )
end
