# Analytical CDF solutions for primary censored distributions

For some pairs of delay and primary event the cdf has a formula. `primary_censored` uses the formula when there is one, and quadrature otherwise, so you do not have to choose. This page shows which pairs have one, and how much time it saves. [Set up](/tutorials/index#setup) shows how to get the packages this page loads.

## Pairs with a formula

`ExponentiallyTilted` comes from ConvolvedDistributions.

| Primary event         | Delays with a closed form                                                                 |
|:--------------------- |:----------------------------------------------------------------------------------------- |
| `Uniform`             | Gamma, LogNormal, Weibull, Exponential, Normal, Beta, Erlang, Chisq, Pareto, InverseGamma |
| `ExponentiallyTilted` | Gamma, LogNormal, Weibull, Exponential, Normal, Uniform, Erlang, Chisq, LogLogistic       |

The tilted formulas are used where their error is small, and quadrature elsewhere. The tilted LogNormal, Weibull and LogLogistic ones are series.

```julia
using CensoredDistributions
using ConvolvedDistributions: AnalyticalSolver, NumericSolver
using Distributions
using BenchmarkTools
using Integrals
using CairoMakie, AlgebraOfGraphics

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)
delay = primary_censored(Gamma(2.0, 3.0), Uniform(0.0, 1.0))
```

```ansi
PrimaryCensored distribution
Parameters:
  dist          = Gamma(2.0, 3.0)
  primary_event = Uniform(0.0, 1.0)
  method        = AnalyticalSolver()
```

## The time it saves

Each pair of bars is the time to evaluate one cdf. The longer bar forces quadrature with `method = NumericSolver()`.

```julia
time_cdf(d) = 1.0e6 * @belapsed(cdf($d, 5.0), samples = 50)
delays = [
    "Gamma" => Gamma(2.0, 3.0), "LogNormal" => LogNormal(1.5, 0.75),
    "Weibull" => Weibull(2.0, 5.0),
]
window = Uniform(0.0, 1.0)
timings = (
    delay = repeat(first.(delays), 2),
    time = [
        [time_cdf(primary_censored(d, window)) for (_, d) in delays];
        [
            time_cdf(primary_censored(d, window; method = NumericSolver()))
                for (_, d) in delays
        ]
    ],
    method = repeat(["formula", "quadrature"]; inner = length(delays)),
)
draw(
    data(timings) *
        mapping(
        :delay => "", :time => "Time for one cdf (µs)",
        color = :method => "", dodge = :method
    ) *
        visual(BarPlot);
    figure = (size = (600, 350),)
)
```

![](goghinm.png){width=600px height=350px}

## Pairs with no formula

Any other primary event works in the same way. Here infections cluster around the middle of the day.

```julia
midday = truncated(Normal(0.5, 0.1), 0.0, 1.0)
ts = collect(range(0.0, 4.0; length = 200))
curves = (
    t = repeat(ts, 2),
    density = [
        pdf.(primary_censored(Exponential(1.0), window), ts);
        pdf.(primary_censored(Exponential(1.0), midday), ts)
    ],
    primary = repeat(["any time of day", "around midday"]; inner = length(ts)),
)
draw(
    data(curves) *
        mapping(
        :t => "Recorded delay (days)", :density => "Density",
        color = :primary => "Infected"
    ) *
        visual(Lines, linewidth = 2);
    figure = (size = (600, 350),)
)
```

![](msziaeh.png){width=600px height=350px}

The default quadrature works with automatic differentiation. To use another rule, pass it in a solver, here one from Integrals.jl.

```julia
primary_censored(
    Exponential(1.0), midday; method = AnalyticalSolver(HCubatureJL())
);
```

## Add a formula

The formulas are in [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/stable/), and a new one belongs there as a `convolved_cdf` method. CensoredDistributions then uses it without any change.

The Gamma, LogNormal and Weibull formulas for a uniform primary event follow the [analytical solutions vignette](https://primarycensored.epinowcast.org/articles/analytic-solutions.html) of the primarycensored R package. [[1](/reference/references#park2024estimating)] gives the background.
