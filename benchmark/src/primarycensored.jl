SUITE["PrimaryCensored"] = BenchmarkGroup()

# --- Gamma + Uniform (analytical and numerical) ---
SUITE["PrimaryCensored"]["Gamma+Uniform"] = BenchmarkGroup()
let g = SUITE["PrimaryCensored"]["Gamma+Uniform"]
    delay = Gamma(2.0, 1.0)
    d_analytical = primary_censored(delay, Uniform(0, 1))
    numeric = CensoredDistributions.NumericSolver()
    d_numeric = primary_censored(delay, Uniform(0, 1); method = numeric)
    g["analytical"] = BenchmarkGroup()
    _dist_benchmarks!(g["analytical"], d_analytical)
    g["numerical"] = BenchmarkGroup()
    _dist_benchmarks!(g["numerical"], d_numeric)
end

# --- LogNormal + Uniform (analytical and numerical) ---
SUITE["PrimaryCensored"]["LogNormal+Uniform"] = BenchmarkGroup()
let g = SUITE["PrimaryCensored"]["LogNormal+Uniform"]
    delay = LogNormal(1.5, 0.75)
    d_analytical = primary_censored(delay, Uniform(0, 1))
    numeric = CensoredDistributions.NumericSolver()
    d_numeric = primary_censored(delay, Uniform(0, 1); method = numeric)
    g["analytical"] = BenchmarkGroup()
    _dist_benchmarks!(g["analytical"], d_analytical)
    g["numerical"] = BenchmarkGroup()
    _dist_benchmarks!(g["numerical"], d_numeric)
end

# --- Weibull + Uniform (analytical and numerical) ---
SUITE["PrimaryCensored"]["Weibull+Uniform"] = BenchmarkGroup()
let g = SUITE["PrimaryCensored"]["Weibull+Uniform"]
    delay = Weibull(2.0, 3.0)
    d_analytical = primary_censored(delay, Uniform(0, 1))
    numeric = CensoredDistributions.NumericSolver()
    d_numeric = primary_censored(delay, Uniform(0, 1); method = numeric)
    g["analytical"] = BenchmarkGroup()
    _dist_benchmarks!(g["analytical"], d_analytical)
    g["numerical"] = BenchmarkGroup()
    _dist_benchmarks!(g["numerical"], d_numeric)
end

# --- Exponential + Uniform (numerical only - no analytical solution) ---
SUITE["PrimaryCensored"]["Exponential+Uniform"] = BenchmarkGroup()
let g = SUITE["PrimaryCensored"]["Exponential+Uniform"]
    d = primary_censored(Exponential(2.0), Uniform(0, 1))
    g["numerical"] = BenchmarkGroup()
    _dist_benchmarks!(g["numerical"], d)
end

# --- Gamma + Exponential (numerical only - non-Uniform primary) ---
SUITE["PrimaryCensored"]["Gamma+Exponential"] = BenchmarkGroup()
let g = SUITE["PrimaryCensored"]["Gamma+Exponential"]
    d = primary_censored(Gamma(2.0, 1.0), Exponential(0.5))
    g["numerical"] = BenchmarkGroup()
    _dist_benchmarks!(g["numerical"], d)
end

# --- LogNormal + Exponential (numerical only - non-Uniform primary) ---
SUITE["PrimaryCensored"]["LogNormal+Exponential"] = BenchmarkGroup()
let g = SUITE["PrimaryCensored"]["LogNormal+Exponential"]
    d = primary_censored(LogNormal(1.5, 0.75), Exponential(0.5))
    g["numerical"] = BenchmarkGroup()
    _dist_benchmarks!(g["numerical"], d)
end
