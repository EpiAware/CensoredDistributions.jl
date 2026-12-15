SUITE["IntervalCensored"] = BenchmarkGroup()

# --- Regular intervals ---
SUITE["IntervalCensored"]["Regular"] = BenchmarkGroup()
let
    d = interval_censored(LogNormal(1.5, 0.75), 1.0)
    _dist_benchmarks!(SUITE["IntervalCensored"]["Regular"], d)
end

# --- Arbitrary intervals ---
SUITE["IntervalCensored"]["Arbitrary"] = BenchmarkGroup()
let
    boundaries = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
    d = interval_censored(LogNormal(1.5, 0.75), boundaries)
    _dist_benchmarks!(SUITE["IntervalCensored"]["Arbitrary"], d)
end

# --- Exponential with regular intervals ---
SUITE["IntervalCensored"]["Exponential"] = BenchmarkGroup()
let
    d = interval_censored(Exponential(2.0), 1.0)
    _dist_benchmarks!(SUITE["IntervalCensored"]["Exponential"], d)
end
