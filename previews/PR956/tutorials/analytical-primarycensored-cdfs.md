# Analytical CDF solutions for primary censored distributions

This tutorial demonstrates the analytical CDF solutions available in CensoredDistributions.jl. These analytical solutions provide significant performance improvements over numerical integration whilst maintaining machine precision accuracy.

## Overview

Primary event censoring occurs when the exact time of an initiating event is unknown but falls within a known window. The observed time is the sum of:
1. The primary event time (uncertain, within a window)

2. A delay from the primary event to observation

CensoredDistributions.jl provides analytical solutions for certain distribution combinations, automatically using them when available for optimal performance.

## Currently supported analytical solutions

|                       Delay Distribution | Primary Distribution |     Status |
| ----------------------------------------:| --------------------:| ----------:|
|                Gamma, LogNormal, Weibull |              Uniform | Analytical |
| Exponential, Normal, Beta, Erlang, Chisq |              Uniform | Analytical |
|                     Pareto, InverseGamma |              Uniform | Analytical |
|                                   Others |                  Any |  Numerical |

The closed forms live in [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/), which `primary_censored` uses for every evaluation. The Gamma, LogNormal and Weibull solutions follow the derivations implemented in the [primarycensored R package](https://primarycensored.epinowcast.org/), with detailed mathematical formulations available in their [analytical solutions vignette](https://primarycensored.epinowcast.org/articles/analytic-solutions.html).

### Packages used

```julia
using CensoredDistributions
using ConvolvedDistributions: AnalyticalSolver, NumericSolver
using Distributions
using BenchmarkTools
using CairoMakie
using AlgebraOfGraphics
using DataFramesMeta
using Printf
using Statistics
using Integrals

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)
```

## Automatic method selection

CensoredDistributions.jl automatically selects the appropriate method:
- **Analytical** solutions when available (optimal performance)

- **Numerical** integration as fallback

Let's see this in action with a Gamma distribution:

```julia
# Create a Gamma distribution for delays
gamma_delay = Gamma(2.0, 3.0)

# Primary event window (uniform over 1 day)
primary_uniform = Uniform(0.0, 1.0)

# Default: uses analytical solution for Gamma
pc_gamma_analytical = primary_censored(
    gamma_delay, primary_uniform
)

# Force numerical integration
pc_gamma_numerical = primary_censored(
    gamma_delay, primary_uniform; method = NumericSolver()
)

# Store solver types for display
solver_types = (
    analytical = typeof(CensoredDistributions.solver_method(pc_gamma_analytical)),
    numerical = typeof(CensoredDistributions.solver_method(pc_gamma_numerical)),
)
```

```ansi
(analytical = ConvolvedDistributions.AnalyticalSolver{ConvolvedDistributions.GaussLegendre{ConvolvedDistributions._GL{Vector{Float64}, Vector{Float64}}}}, numerical = ConvolvedDistributions.NumericSolver{ConvolvedDistributions.GaussLegendre{ConvolvedDistributions._GL{Vector{Float64}, Vector{Float64}}}})
```

Let's verify both methods give the same results:
Show plotting code

```julia
x_compare = 0:0.5:10
cdf_analytical_vals = cdf.(pc_gamma_analytical, x_compare)
cdf_numerical_vals = cdf.(pc_gamma_numerical, x_compare)

cdf_compare_df = vcat(
    DataFrame(
        x = collect(x_compare),
        cdf = cdf_analytical_vals,
        method = "Analytical"
    ),
    DataFrame(
        x = collect(x_compare),
        cdf = cdf_numerical_vals,
        method = "Numerical"
    )
)

fig_cdf_compare = draw(
    data(cdf_compare_df) *
        mapping(:x, :cdf => "CDF", color = :method => "Method") *
        visual(Lines, linewidth = 2);
    axis = (title = "CDF Comparison: Analytical vs Numerical",)
);
```

```julia
fig_cdf_compare
```

![](enkbypi.png){width=600px height=450px}

## Performance comparison

Let's benchmark the performance difference between analytical and numerical methods:

```julia
# Create distributions for benchmarking
lognormal_delay = LogNormal(1.5, 0.75)
weibull_delay = Weibull(2.0, 1.5)

function benchmark_cdf_methods(
        dist, primary, name;
        x_values = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    )
    # Create both versions
    d_analytical = primary_censored(dist, primary)
    d_numerical = primary_censored(
        dist, primary; method = NumericSolver()
    )

    # Benchmark at multiple x values
    speedups = Float64[]
    analytical_times = Float64[]
    numerical_times = Float64[]

    for x in x_values
        bench_analytical = @benchmark(cdf($d_analytical, $x), samples = 100)
        bench_numerical = @benchmark(cdf($d_numerical, $x), samples = 100)

        # Extract times in microseconds
        time_analytical = median(
            bench_analytical
        ).time / 1000
        time_numerical = median(
            bench_numerical
        ).time / 1000

        push!(analytical_times, time_analytical)
        push!(numerical_times, time_numerical)
        push!(
            speedups, time_numerical / time_analytical
        )
    end

    return (
        name = name,
        x_values = x_values,
        analytical_μs = analytical_times,
        numerical_μs = numerical_times,
        speedups = speedups,
        mean_speedup = mean(speedups),
        median_speedup = median(speedups),
        min_speedup = minimum(speedups),
        max_speedup = maximum(speedups),
    )
end

# Run benchmarks for all supported distributions
benchmark_results = [
    benchmark_cdf_methods(
        gamma_delay, primary_uniform, "Gamma"
    ),
    benchmark_cdf_methods(
        lognormal_delay, primary_uniform, "LogNormal"
    ),
    benchmark_cdf_methods(
        weibull_delay, primary_uniform, "Weibull"
    ),
];
```

Show plotting code

```julia
# Summary statistics: build long-form DataFrames for AoG
dist_names = [r.name for r in benchmark_results]
mean_speedups = [r.mean_speedup for r in benchmark_results]
min_speedups = [r.min_speedup for r in benchmark_results]
max_speedups = [r.max_speedup for r in benchmark_results]

summary_df = DataFrame(
    distribution = dist_names,
    mean_speedup = mean_speedups,
    low = mean_speedups .- min_speedups,
    high = max_speedups .- mean_speedups
)

speedup_long_df = vcat(
    [
        DataFrame(
            distribution = r.name,
            x = r.x_values,
            speedup = r.speedups
        ) for r in benchmark_results
    ]...
)

times_long_df = vcat(
    [
        vcat(
            DataFrame(
                distribution = r.name,
                x = r.x_values,
                time_us = r.analytical_μs,
                method = "Analytical"
            ),
            DataFrame(
                distribution = r.name,
                x = r.x_values,
                time_us = r.numerical_μs,
                method = "Numerical"
            )
        ) for r in benchmark_results
    ]...
)

fig_benchmarks = Figure(size = (700, 900))

# Mean performance improvement (bar) with error bars
ax1 = Axis(
    fig_benchmarks[1, 1],
    title = "Mean Performance Improvement",
    ylabel = "Speedup Factor",
    xticks = (1:length(dist_names), dist_names)
)
barplot!(
    ax1, 1:length(dist_names), mean_speedups,
    color = :steelblue
)
errorbars!(
    ax1, 1:length(dist_names), mean_speedups,
    summary_df.low, summary_df.high;
    whiskerwidth = 10
)
for (i, speedup) in enumerate(mean_speedups)
    text!(
        ax1, i, speedup + 5;
        text = @sprintf("%.0fx", speedup),
        align = (:center, :bottom)
    )
end

# Speedup by x (log x)
draw!(
    fig_benchmarks[2, 1],
    data(speedup_long_df) *
        mapping(
        :x,
        :speedup => "Speedup Factor",
        color = :distribution => "Distribution"
    ) *
        (
        visual(Lines, linewidth = 2) +
            visual(Scatter, markersize = 8)
    );
    axis = (
        title = "Speedup Factor by x Value",
        xscale = log10,
    )
)

# Computation time comparison (log-log)
draw!(
    fig_benchmarks[3, 1],
    data(times_long_df) *
        mapping(
        :x,
        :time_us => "Time (microseconds)",
        color = :distribution => "Distribution",
        linestyle = :method => "Method"
    ) *
        visual(Lines, linewidth = 2);
    axis = (
        title = "Computation Time Comparison",
        xscale = log10,
        yscale = log10,
    )
);
```

```julia
fig_benchmarks
```

![](nvbmjcs.png){width=700px height=900px}

## Accuracy verification

The analytical solutions maintain machine precision accuracy. Let's verify this:

```julia
function compare_accuracy(dist, primary, name, x_range)
    d_analytical = primary_censored(dist, primary)
    d_numerical = primary_censored(
        dist, primary; method = NumericSolver()
    )

    # Compute CDFs
    cdf_analytical = [cdf(d_analytical, x) for x in x_range]
    cdf_numerical = [cdf(d_numerical, x) for x in x_range]

    # Compute absolute errors
    abs_errors = abs.(cdf_analytical .- cdf_numerical)

    return (
        name = name,
        x = x_range,
        analytical = cdf_analytical,
        numerical = cdf_numerical,
        errors = abs_errors,
        max_error = maximum(abs_errors),
    )
end

x_test = range(0.1, 20, length = 100)

accuracy_gamma = compare_accuracy(
    gamma_delay, primary_uniform, "Gamma", x_test
)
accuracy_lognormal = compare_accuracy(
    lognormal_delay, primary_uniform,
    "LogNormal", x_test
)
accuracy_weibull = compare_accuracy(
    weibull_delay, primary_uniform,
    "Weibull", x_test
)

# Store accuracy results for display
max_errors = (
    gamma = accuracy_gamma.max_error,
    lognormal = accuracy_lognormal.max_error,
    weibull = accuracy_weibull.max_error,
)
```

```ansi
(gamma = 2.886579864025407e-15, lognormal = 1.4186568586538328e-14, weibull = 9.992007221626409e-16)
```

Show plotting code

```julia
# Build long-form DataFrames for CDF and error plots
cdf_accuracy_df = vcat(
    DataFrame(
        x = collect(accuracy_gamma.x),
        cdf = accuracy_gamma.analytical,
        distribution = "Gamma"
    ),
    DataFrame(
        x = collect(accuracy_lognormal.x),
        cdf = accuracy_lognormal.analytical,
        distribution = "LogNormal"
    ),
    DataFrame(
        x = collect(accuracy_weibull.x),
        cdf = accuracy_weibull.analytical,
        distribution = "Weibull"
    )
)

error_df = vcat(
    DataFrame(
        x = collect(accuracy_gamma.x),
        err = accuracy_gamma.errors .+ 1.0e-17,
        distribution = "Gamma"
    ),
    DataFrame(
        x = collect(accuracy_lognormal.x),
        err = accuracy_lognormal.errors .+ 1.0e-17,
        distribution = "LogNormal"
    ),
    DataFrame(
        x = collect(accuracy_weibull.x),
        err = accuracy_weibull.errors .+ 1.0e-17,
        distribution = "Weibull"
    )
)

fig_acc = Figure(size = (700, 600))

draw!(
    fig_acc[1, 1],
    data(cdf_accuracy_df) *
        mapping(
        :x,
        :cdf => "CDF",
        color = :distribution => "Distribution"
    ) *
        visual(Lines, linewidth = 2);
    axis = (
        title = "CDF Comparison: Analytical vs Numerical",
    )
)

draw!(
    fig_acc[2, 1],
    data(error_df) *
        mapping(
        :x,
        :err => "Absolute Error",
        color = :distribution => "Distribution"
    ) *
        visual(Lines, linewidth = 2);
    axis = (
        title = "Absolute Error: |Analytical - Numerical|",
        yscale = log10,
        limits = (nothing, (1.0e-17, 1.0e-13)),
    )
);
```

```julia
fig_acc
```

![](orhhzwg.png){width=700px height=600px}

## Exploring available closed forms

`PrimaryCensored` wraps `ConvolvedDistributions.Convolved((primary_event, dist))`, so the closed forms come from ConvolvedDistributions. Its `has_closed_form` reports whether a pair evaluates without quadrature:

```julia
using ConvolvedDistributions: convolved, has_closed_form

closed_forms = [
    string(nameof(typeof(delay))) =>
        has_closed_form(convolved(primary_uniform, delay))
        for delay in (
            gamma_delay, Gamma(2.0, 1.5), LogNormal(1.5, 0.75),
            Weibull(2.0, 1.5), Exponential(2.0), Normal(5.0, 1.0),
        )
]
```

```ansi
6-element Vector{Pair{String, Bool}}:
       "Gamma" => 1
       "Gamma" => 1
   "LogNormal" => 1
     "Weibull" => 1
 "Exponential" => 1
      "Normal" => 1
```

## Custom solver options

The `method` keyword sets the quadrature used whenever no closed form applies, here for a truncated Normal primary event:

```julia
truncated_primary = truncated(Normal(0.5, 0.3), 0.0, 1.0)

# Default solver (GaussLegendre, AD-friendly)
pc_default = primary_censored(gamma_delay, truncated_primary)

# Custom solver (HCubatureJL from Integrals.jl)
pc_custom = primary_censored(
    gamma_delay, truncated_primary; method = AnalyticalSolver(HCubatureJL())
)

solver_info = (
    default = typeof(CensoredDistributions.solver_method(pc_default).solver),
    custom = typeof(CensoredDistributions.solver_method(pc_custom).solver),
)
```

```ansi
(default = ConvolvedDistributions.GaussLegendre{ConvolvedDistributions._GL{Vector{Float64}, Vector{Float64}}}, custom = Integrals.HCubatureJL{typeof(LinearAlgebra.norm), Nothing})
```

## Adding analytical solutions

New closed forms for a delay and a `Uniform` primary event belong in ConvolvedDistributions, which `PrimaryCensored` uses automatically. Derive the formula following the [primarycensored R package vignette](https://primarycensored.epinowcast.org/articles/analytic-solutions.html), then add it there as a `ConvolvedDistributions.convolved_cdf` method with tests against numerical integration.

## Summary

The analytical CDF solutions in CensoredDistributions.jl provide:
1. **Automatic optimisation**: The package automatically uses analytical solutions when available

2. **Significant speedup**: 15-100x performance improvement over numerical integration

3. **Machine precision accuracy**: Errors typically &lt; 1e-15

4. **Consistent API**: Same interface whether using analytical or numerical methods

5. **Flexibility**: Can force numerical methods or use custom solvers when needed

### References
- [primarycensored R package](https://primarycensored.epinowcast.org/): Reference implementation with mathematical derivations

- [Analytical solutions vignette](https://primarycensored.epinowcast.org/articles/analytic-solutions.html): Detailed mathematical formulations

- [[1](/reference/references#park2024estimating)]: Background on truncation and double interval censoring
