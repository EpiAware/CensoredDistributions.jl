# [Frequently Asked Questions](@id faq)

If you have a question that is not answered here, please open a discussion on the GitHub repository.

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

```@example faq
using CensoredDistributions, Distributions

# Delay distribution (e.g., incubation period)
delay_dist = Gamma(2, 3)

# Primary event distribution (e.g., infection within a day)
primary_dist = Uniform(0, 1)

# Create censored distribution
censored_dist = primary_censored(delay_dist, primary_dist)
```

### Q: What's the difference between the different types of censoring?

**A:**
- **Primary event censoring**: The timing of the initial event in a delay distribution is uncertain.
  See the [tutorials](@ref tutorials) for detailed examples.
- **Interval censoring**: Continuous values are observed only within discrete intervals.
  See the [API documentation](@ref "Public API") for `interval_censored`.
- **Double interval censoring**: Combines both types of censoring.
  See `double_interval_censored` in the [API documentation](@ref "Public API").

### Q: How do I convolve a censored delay with a timeseries?

**A:** Load [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) 0.2.1 or later alongside CensoredDistributions.
This activates an extension that lets you pass a regular-grid interval-censored delay straight to `Convolution` (or `Recurrence`).
It reads the delay's discretised mass function via `delay_masses` and convolves it with a series sampled on the same grid, for example infections to expected observations.
The grid width defaults to `1`; pass `width = w` to match the `interval` you chose when building the delay.
Use `double_interval_censored(dist, primary_event; interval = w)` for the interval-binned discretisation of a continuous delay.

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

**A:** For maximum likelihood, give the negative log likelihood to an optimiser.
Here [Optim.jl](https://julianlsolvers.github.io/Optim.jl/stable/) recovers the shape and scale behind 1,000 simulated delays, on the log scale so that they stay positive:

```@example faq
using Optim, Random

recorded(shape, scale) = double_interval_censored(
    Gamma(shape, scale), Uniform(0, 1); upper = 15, interval = 1
)
delays = rand(Xoshiro(1), recorded(2, 3), 1_000)
fit = optimize(θ -> -sum(logpdf(recorded(exp.(θ)...), delays)), zeros(2))
exp.(Optim.minimizer(fit))
```

For Bayesian inference, see [Fitting with Turing.jl](fitting-with-turing.md), and [Covariates and groups](covariates-and-groups.md) for a delay that differs between people.

### Q: Which distributions have analytical solutions for better performance?

**A:** See the Analytical CDF Solutions tutorial in the [tutorials](@ref tutorials) section for details on which distribution combinations have closed forms.

### Q: Can I use this with automatic differentiation?

**A:** Yes.
See [Choosing a backend](@ref ad-backends) on the AD comparison page for a worked example and per-backend timings.
That page times a selection of the models that the gradient tests cover, and the [full list](https://github.com/EpiAware/CensoredDistributions.jl/blob/main/test/ADFixtures/src/ADFixtures.jl) is in the package's tests.
The CI badges on the repo README track which backend/scenario pairs currently pass.

On any backend, build a truncated delay or primary event that has fitted parameters with `truncated_ad_safe` from EpiAwareADTools, in place of `truncated`.
With `truncated`, gradients can be wrong when very little of the law is kept.
A compiled ReverseDiff tape can also give wrong gradients at new parameters, and ReverseDiff gives an error for a truncated `Gamma`.
The bounds given to `double_interval_censored` need no such care.

With Enzyme in forward mode, pass data and settings into the function that scores them by position, rather than reading them from global variables:

```julia
score(p, event, upper, width, y) = logpdf(
    double_interval_censored(LogNormal(p[1], p[2]), event; upper, interval = width), y
)
f = p -> score(p, event, upper, width, y)
```

Enzyme forward can silently give a wrong gradient when a keyword argument, here or in `truncated`, is a global variable that is not `const`.
The other backends are not affected.

### Q: How accurate are the closed forms and the numerical fallback?

**A:** The default solver uses a closed form where one exists and Gauss–Legendre quadrature (eight nodes per panel) otherwise.
`method = NumericSolver()` forces quadrature everywhere, with ConvolvedDistributions' own default rule.
Against an adaptive quadrature reference (QuadGK, `rtol = 1e-13`), the largest CDF error over delays 0.05 to 30 was:

| Delay and primary event | Default | `NumericSolver()` |
|:--|:--|:--|
| `Gamma(2, 1.5)`, `Uniform(0, 1)` | 4e-15 | 3e-16 |
| `LogNormal(1.5, 0.75)`, `Uniform(0, 1)` | 6e-15 | 3e-16 |
| `Weibull(1.5, 3)`, `Uniform(0, 1)` | 6e-15 | 2e-16 |
| `Gamma(2, 1.5)`, `ExponentiallyTilted(0, 1, 1.5)` | 6e-16 | 6e-16 |
| `LogNormal(1.5, 0.75)`, `ExponentiallyTilted(0, 1, 1.5)` | 3e-12 | 6e-16 |
| `Weibull(0.8, 3)`, `ExponentiallyTilted(0, 1, 1.5)` | 2e-14 | 2e-14 |

The tilted closed forms are used where their error is small, and the general convolution path elsewhere.
Interval-censored masses in the upper tail are differenced on the survival side, so they keep their relative accuracy.
The test suite checks far-tail log masses of a double interval censored Gamma against a `BigFloat` reference to a relative tolerance of `1e-10`.

### Q: How do I add a closed form for another delay distribution?

**A:** The primary-censored closed forms live in [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/), in `src/uniform_window.jl` for a uniform primary event and `src/tilted_window.jl` for an exponentially tilted one.
Add the method there, and `primary_censored` picks it up through the default solver.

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

**A:** Use the citation metadata in `CITATION.cff` in the repository root, which GitHub shows as a "Cite this repository" button.
A version-specific DOI is available at [https://doi.org/10.5281/zenodo.18474651](https://doi.org/10.5281/zenodo.18474651).

### Q: I want to contribute to development

**A:** See the [Developer FAQ](@ref developer-faq) and [Contributing Guide](@ref contributing) for development-specific questions and guidelines.

## Getting help

Still have questions?

- **Package-specific**: Open a [GitHub Discussion](https://github.com/EpiAware/CensoredDistributions.jl/discussions)
- **General Julia help**: [Julia Discourse](https://discourse.julialang.org/) or [Julia Slack](https://julialang.org/slack/)
- **Bug reports**: [GitHub Issues](https://github.com/EpiAware/CensoredDistributions.jl/issues)
