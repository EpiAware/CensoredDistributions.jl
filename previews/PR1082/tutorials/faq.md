# Frequently Asked Questions

If you have a question that is not answered here, please open a discussion on the GitHub repository.

## Working with tutorials

### Q: How can I run the tutorial notebooks?

**A:** You have two options:

**Option 1: Copy and paste (easiest)**
- Copy code blocks from the online tutorials

- Paste into your Julia REPL or script

- Modify as needed for your analysis

**Option 2: Run tutorial scripts directly**
1. Follow [Set up](/tutorials/index#setup), which starts Julia with the packages the tutorials load.

2. Run a tutorial: `include("docs/src/tutorials/analytical-primarycensored-cdfs.jl")`

The tutorial `.jl` files are plain Julia scripts that can be run top-to-bottom in the REPL or executed as scripts.

## Using the package

### Q: How do I create a primary censored distribution?

**A:** Use the `primary_censored` function:

```julia
using CensoredDistributions, Distributions

# Delay distribution (e.g., incubation period)
delay_dist = Gamma(2, 3)

# Primary event distribution (e.g., infection within a day)
primary_dist = Uniform(0, 1)

# Create censored distribution
censored_dist = primary_censored(delay_dist, primary_dist)
```

```ansi
PrimaryCensored distribution
Parameters:
  dist          = Gamma(2.0, 3.0)
  primary_event = Uniform(0.0, 1.0)
  method        = AnalyticalSolver()
```

### Q: What's the difference between the different types of censoring?

**A:**
- **Primary event censoring**: The timing of the initial event in a delay distribution is uncertain. See the [tutorials](/tutorials/index#tutorials) for detailed examples.

- **Interval censoring**: Continuous values are observed only within discrete intervals. See the [API documentation](/lib/public#Public-API) for `interval_censored`.

- **Double interval censoring**: Combines both types of censoring. See `double_interval_censored` in the [API documentation](/lib/public#Public-API).

### Q: How do I convolve a censored delay with a timeseries?

**A:** Load [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) 0.2.1 or later alongside CensoredDistributions. This activates an extension that lets you pass a regular-grid interval-censored delay straight to `Convolution` (or `Recurrence`). It reads the delay's discretised mass function via `delay_masses` and convolves it with a series sampled on the same grid, for example infections to expected observations. The grid width defaults to `1`; pass `width = w` to match the `interval` you chose when building the delay. Use `double_interval_censored(dist, primary_event; interval = w)` for the interval-binned discretisation of a continuous delay.

```julia
using CensoredDistributions, ComposableRecurrences, Distributions

# Daily grid (interval = 1): series is one value per day.
delay = double_interval_censored(LogNormal(1.5, 0.75), Uniform(0, 1); interval = 1)
infections = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0]
expected_counts = Convolution(delay; lags = 7)(infections)

# Weekly grid (interval = 7): pass width = 7 to match the delay interval.
weekly_delay = double_interval_censored(LogNormal(2.5, 0.75), Uniform(0, 7); interval = 7)
weekly_expected = Convolution(weekly_delay; lags = 7, width = 7)(infections)
```

### Q: How do I fit censored distributions to data?

**A:** For maximum likelihood, give the negative log likelihood to an optimiser. Here [Optim.jl](https://julianlsolvers.github.io/Optim.jl/stable/) recovers the shape and scale behind 1,000 simulated delays, on the log scale so that they stay positive:

```julia
using Optim, Random

recorded(shape, scale) = double_interval_censored(
    Gamma(shape, scale), Uniform(0, 1); upper = 15, interval = 1
)
delays = rand(Xoshiro(1), recorded(2, 3), 1_000)
fit = optimize(θ -> -sum(logpdf(recorded(exp.(θ)...), delays)), zeros(2))
exp.(Optim.minimizer(fit))
```

```ansi
2-element Vector{Float64}:
 1.928874419523385
 3.138934426277829
```

For Bayesian inference, see [Fitting with Turing.jl](fitting-with-turing.md), and [Covariates and groups](covariates-and-groups.md) for a delay that differs between people.

### Q: Can my data have `missing` values?

**A:** Scoring a `missing` delay raises an error, so remove those records first, along with their `upper` and `lower`. A column of a table may still be typed to hold `missing` when none is left; `Float64.(delays)` converts it. If the event had not happened by the end of day `t`, the record still counts: score it with `logccdf(d, t)`, where `d` has no `upper`.

### Q: Which distributions have analytical solutions for better performance?

**A:** See the Analytical CDF Solutions tutorial in the [tutorials](/tutorials/index#tutorials) section for details on which distribution combinations have closed forms.

### Q: Can I use this with automatic differentiation?

**A:** Yes. See [Choosing a backend](/benchmarks/ad-comparison#ad-backends) on the AD comparison page for a worked example and per-backend timings. The CI badges on the repo README track which backend/scenario pairs currently pass.

On any backend, build a truncated delay or primary event that has fitted parameters with `truncated_ad_safe` from EpiAwareADTools, in place of `truncated`. With `truncated`, gradients can be wrong when very little of the law is kept. A compiled ReverseDiff tape can also give wrong gradients at new parameters, and ReverseDiff gives an error for a truncated `Gamma`. The bounds given to `double_interval_censored` need no such care.

### Q: How accurate are the closed forms and the numerical fallback?

**A:** The default solver uses a closed form where one exists and Gauss–Legendre quadrature otherwise. `method = NumericSolver()` forces quadrature everywhere. Against an adaptive quadrature reference (QuadGK, `rtol = 1e-13`), the largest CDF error over delays 0.05 to 30 was:

| Delay and primary event                                  | Default | `NumericSolver()` |
|:-------------------------------------------------------- |:------- |:----------------- |
| `Gamma(2, 1.5)`, `Uniform(0, 1)`                         | 2e-14   | 2e-16             |
| `LogNormal(1.5, 0.75)`, `Uniform(0, 1)`                  | 4e-15   | 5e-16             |
| `Weibull(1.5, 3)`, `Uniform(0, 1)`                       | 2e-10   | 2e-16             |
| `Gamma(2, 1.5)`, `ExponentiallyTilted(0, 1, 1.5)`        | 2e-13   | 2e-16             |
| `LogNormal(1.5, 0.75)`, `ExponentiallyTilted(0, 1, 1.5)` | 3e-14   | 3e-14             |
| `Weibull(0.8, 3)`, `ExponentiallyTilted(0, 1, 1.5)`      | 5e-16   | 5e-16             |

Beside a tilted primary event, a closed form is used where its error is small, and a short integral elsewhere. Interval-censored masses in the upper tail are differenced on the survival side, so they keep their relative accuracy. The test suite checks far-tail log masses of a double interval censored Gamma against a `BigFloat` reference to a relative tolerance of `1e-10`.

### Q: How do I use a delay distribution of my own?

**A:** Define a type with the methods below, and use it like any other delay. Here is a Lomax distribution, which Distributions.jl does not have:

```julia
using CensoredDistributions, Distributions

struct Lomax{T <: Real} <: ContinuousUnivariateDistribution
    shape::T
    scale::T
end

Distributions.minimum(::Lomax) = 0.0
Distributions.maximum(::Lomax) = Inf
Distributions.params(d::Lomax) = (d.shape, d.scale)
Distributions.logpdf(d::Lomax, x::Real) = x < 0 ? -Inf :
    log(d.shape / d.scale) - (d.shape + 1) * log1p(x / d.scale)
Distributions.cdf(d::Lomax, x::Real) =
    x <= 0 ? 0.0 : -expm1(-d.shape * log1p(x / d.scale))
Distributions.quantile(d::Lomax, p::Real) =
    d.scale * expm1(-log1p(-p) / d.shape)

recorded(shape, scale) = double_interval_censored(
    Lomax(shape, scale), Uniform(0, 1); upper = 30, interval = 1
)
score(θ) = logpdf(recorded(θ...), 3)
score([3.0, 6.0])
```

```ansi
-2.2894446563906077
```

Its gradient works too:

```julia
using ForwardDiff

ForwardDiff.gradient(score, [3.0, 6.0])
```

```ansi
2-element Vector{Float64}:
 -0.07141929855600727
  0.0529347076258877
```

| Method                                | Needed for                                          |
|:------------------------------------- |:--------------------------------------------------- |
| `minimum`, `maximum`, `logpdf`, `cdf` | scoring                                             |
| `params`                              | the mean, quantiles, and gradients with ReverseDiff |
| `quantile`                            | `rand`                                              |

Each score is then found by quadrature, which takes about 300 µs here. Beside a `Uniform` primary event a closed form takes about 0.6 µs. It needs the mean of the delay below and above a time $t$, $\int_{-\infty}^t u f(u) \, \mathrm{d}u$ and $\int_t^\infty u f(u) \, \mathrm{d}u$:

```julia
using ConvolvedDistributions: ConvolvedDistributions

function ConvolvedDistributions.upper_partial_expectation(d::Lomax)
    return function (t)
        s = max(t, 0)
        return (s + (d.scale + s) / (d.shape - 1)) * ccdf(d, s)
    end
end
function ConvolvedDistributions.partial_expectation(d::Lomax)
    above = ConvolvedDistributions.upper_partial_expectation(d)
    return t -> above(0) - above(t)
end

score([3.0, 6.0])
```

```ansi
-2.2894446563906126
```

This form holds for a shape above one, where the mean is finite.

If your type is a known distribution held by other parameters, such as a `Gamma` by its mean, define [`ConvolvedDistributions.native_law` and `has_native_law`](https://convolveddistributions.epiaware.org/dev/) instead. It then scores as fast as that distribution.

## Common issues

### Q: I get "Package not found" errors

**A:** Make sure you're in the right environment:

```julia
using Pkg
Pkg.activate(".")           # Activate current directory
Pkg.instantiate()           # Install dependencies
Pkg.add("CensoredDistributions")  # Add the package if needed
```

### Q: How do I cite this package?

**A:** Use the citation metadata in `CITATION.cff` in the repository root, which GitHub shows as a "Cite this repository" button. A version-specific DOI is available at [https://doi.org/10.5281/zenodo.18474651](https://doi.org/10.5281/zenodo.18474651).

### Q: I want to contribute to development

**A:** See the [Developer FAQ](/developer/faq#developer-faq) and [Contributing Guide](/developer/contributing#contributing) for development-specific questions and guidelines.

## Getting help

Still have questions?
- **Package-specific**: Open a [GitHub Discussion](https://github.com/EpiAware/CensoredDistributions.jl/discussions)

- **General Julia help**: [Julia Discourse](https://discourse.julialang.org/) or [Julia Slack](https://julialang.org/slack/)

- **Bug reports**: [GitHub Issues](https://github.com/EpiAware/CensoredDistributions.jl/issues)
