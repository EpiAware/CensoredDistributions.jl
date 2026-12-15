# The primary event became positional in 0.3; the base-branch comparison still
# builds the keyword form, so pick whichever this version accepts. Remove once
# the comparison base is 0.3 or later.
function _dic(delay, primary; kwargs...)
    return applicable(double_interval_censored, delay, primary) ?
        double_interval_censored(delay, primary; kwargs...) :
        double_interval_censored(delay; primary_event = primary, kwargs...)
end

SUITE["DoubleIntervalCensored"] = BenchmarkGroup()

# --- LogNormal + Uniform ---
SUITE["DoubleIntervalCensored"]["LogNormal+Uniform"] = BenchmarkGroup()
let
    d = _dic(LogNormal(1.5, 0.75), Uniform(0, 1); upper = 10, interval = 1)
    _dist_benchmarks!(SUITE["DoubleIntervalCensored"]["LogNormal+Uniform"], d)
end

# --- Exponential + Uniform ---
SUITE["DoubleIntervalCensored"]["Exponential+Uniform"] = BenchmarkGroup()
let
    d = _dic(Exponential(2.0), Uniform(0, 1); upper = 10, interval = 1)
    _dist_benchmarks!(SUITE["DoubleIntervalCensored"]["Exponential+Uniform"], d)
end
