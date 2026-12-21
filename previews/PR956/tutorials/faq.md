# Frequently Asked Questions

This page contains frequently asked questions about CensoredDistributions.jl. If you have a question that is not answered here, please open a discussion on the GitHub repository.

## Working with tutorials

### Q: How can I run the tutorial notebooks?

**A:** You have two options:

**Option 1: Copy and paste (easiest)**
- Copy code blocks from the online tutorials

- Paste into your Julia REPL or script

- Modify as needed for your analysis

**Option 2: Run tutorial scripts directly**
1. Clone the repository: `git clone https://github.com/EpiAware/CensoredDistributions.jl.git`

2. Start Julia in the repository directory: `julia --project=docs`

3. Run a tutorial: `include("docs/src/tutorials/analytical-primarycensored-cdfs.jl")`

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
  convolved     = Convolved((Uniform(0.0, 1.0), Gamma(2.0, 3.0)), ConvolvedDistributions.AnalyticalSolver{ConvolvedDistributions.GaussLegendre{8}}(GaussLegendre(8)))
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

**A:** See the Fitting with Turing.jl tutorial in the [tutorials](/tutorials/index#tutorials) section for Bayesian inference examples using Turing.jl.

### Q: Which distributions have analytical solutions for better performance?

**A:** See the Analytical CDF Solutions tutorial in the [tutorials](/tutorials/index#tutorials) section for details on which distribution combinations have optimized implementations.

### Q: Can I use this with automatic differentiation?

**A:** Yes. See [Choosing a backend](/benchmarks/ad-comparison#ad-backends) on the AD comparison page for a worked example and per-backend timings. The CI badges on the repo README track which backend/scenario pairs currently pass.

### Q: How accurate are the closed forms and the numerical fallback?

**A:** The default solver uses a closed form where one exists and Gauss–Legendre quadrature (eight nodes per panel) otherwise. `method = NumericSolver()` forces quadrature everywhere. Against an adaptive quadrature reference (QuadGK, `rtol = 1e-13`), the largest CDF error over delays 0.05 to 30 was:

| Delay and primary event                                  | Default | `NumericSolver()` |
|:-------------------------------------------------------- |:------- |:----------------- |
| `Gamma(2, 1.5)`, `Uniform(0, 1)`                         | 4e-15   | 3e-16             |
| `LogNormal(1.5, 0.75)`, `Uniform(0, 1)`                  | 5e-15   | 2e-14             |
| `Weibull(1.5, 3)`, `Uniform(0, 1)`                       | 7e-15   | 3e-8              |
| `Gamma(2, 1.5)`, `ExponentiallyTilted(0, 1, 1.5)`        | 3e-16   | 3e-16             |
| `LogNormal(1.5, 0.75)`, `ExponentiallyTilted(0, 1, 1.5)` | 3e-12   | 2e-14             |
| `Weibull(0.8, 3)`, `ExponentiallyTilted(0, 1, 1.5)`      | 1e-14   | 2e-5              |

Quadrature loses accuracy when the delay density is not smooth at zero, as for a Weibull with shape below 1. Prefer the default solver there, or pass a larger payload such as `NumericSolver(GaussLegendre(; n = 32))`, which brings both Weibull cases below 3e-8. A 64-node rule cannot be requested: it has the same type as ConvolvedDistributions' default payload, which is replaced by the 8-node rule. The tilted closed forms are used where the CDF is at most 0.5, and the general convolution path above that, because the closed forms lose precision in the upper tail. Interval-censored masses in the upper tail are differenced on the survival side, so they keep their relative accuracy. The test suite checks far-tail log masses of a double interval censored Gamma against a `BigFloat` reference to a relative tolerance of `1e-10`.

### Q: How do I add a closed form for another delay distribution?

**A:** The primary-censored closed forms live in [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/), in `src/uniform_window.jl` for a uniform primary event and `src/tilted_window.jl` for an exponentially tilted one. Add the method there, and `primary_censored` picks it up through the default solver.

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
