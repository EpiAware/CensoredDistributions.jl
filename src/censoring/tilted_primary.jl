# --- Closed forms for an exponentially tilted primary event ------------------

# Delays with a closed-form or series tilted-window transform in
# ConvolvedDistributions.
const _TiltedClosedFormDelay = Union{
    Normal, Exponential, Uniform, Gamma, Erlang, Chisq, Weibull, LogNormal,
    LogLogistic,
}

const _TiltedPrimaryCensored = PrimaryCensored{
    <:_TiltedClosedFormDelay, <:ExponentiallyTilted, <:AnalyticalSolver,
}

# The closed forms take differences of CDFs, so they lose precision in the
# upper tail. Use them while the CDF is at most one half and fall back to the
# convolution, whose survival function is accurate, above it.
function _tilted_closed_cdf(d::_TiltedPrimaryCensored, x::Real)
    pe = d.primary_event
    return tilted_window_cdf(
        d.dist, pe.min, pe.max, pe.r, x; method = d.method
    )
end

function _direct_cdf(d::_TiltedPrimaryCensored, x)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return c
    return cdf(_convolved(d), x)
end

function _direct_logcdf(d::_TiltedPrimaryCensored, x)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return log(c)
    return logcdf(_convolved(d), x)
end

function _direct_ccdf(d::_TiltedPrimaryCensored, x)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return 1 - c
    return ccdf(_convolved(d), x)
end

function _direct_logccdf(d::_TiltedPrimaryCensored, x)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return log1p(-c)
    return logccdf(_convolved(d), x)
end

function _direct_pdf(d::_TiltedPrimaryCensored, x)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return _tilted_closed_pdf(d, x)
    return pdf(_convolved(d), x)
end

function _direct_logpdf(d::_TiltedPrimaryCensored, x)
    c = _tilted_closed_cdf(d, x)
    c <= 0.5 && return log(_tilted_closed_pdf(d, x))
    return logpdf(_convolved(d), x)
end

function _tilted_closed_pdf(d::_TiltedPrimaryCensored, x::Real)
    pe = d.primary_event
    return tilted_window_pdf(
        d.dist, pe.min, pe.max, pe.r, x; method = d.method
    )
end
