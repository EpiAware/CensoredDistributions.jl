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

# --- Thirty days at once ---
# The daily masses, as a renewal model takes them, from `pdf` or as differences
# of one vector `cdf`.

let
    suite = SUITE["DoubleIntervalCensored"]["Thirty days"] = BenchmarkGroup()
    days = collect(0.0:29.0)
    masses(d, days) = diff(cdf(d, days))
    for (name, delay) in (
                "LogNormal" => LogNormal(1.5, 0.5), "Gamma" => Gamma(2.0, 3.0),
            ),
            (bound, lower) in (
                "no lower bound" => nothing, "lower below median" => 1,
                "lower above median" => 10,
            )
        d = _dic(delay, Uniform(0, 1); lower, interval = 1)
        group = suite["$name, $bound"] = BenchmarkGroup()
        group["logpdf"] = @benchmarkable logpdf($d, $days)
        group["pdf"] = @benchmarkable pdf($d, $days)
        group["cdf"] = @benchmarkable cdf($d, $days)
        group["masses from cdf"] = @benchmarkable $masses($d, $days)
    end
end

# --- A law of its own for each record ---
# Records with a group effect and their own truncation point, so nothing is
# shared between them.

let
    ys = repeat([0, 1, 2, 3, 4, 6, 9, 14], 12)
    uppers = repeat([60, 40, 25, 18], 24)
    means = repeat([1.1, 1.3, 1.6], 32)
    function per_record(ys, uppers, means)
        return sum(zip(ys, uppers, means)) do (y, upper, mean)
            law = _dic(
                LogNormal(mean, 0.55), Uniform(0, 1); upper, interval = 1
            )
            logpdf(law, y)
        end
    end
    SUITE["DoubleIntervalCensored"]["One law per record"] =
        @benchmarkable $per_record($ys, $uppers, $means)
end
