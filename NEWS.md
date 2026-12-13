Ongoing releases are documented in GitHub releases,

## v0.3.0

A breaking release that aligns the package with the EpiAware ecosystem.

### Breaking changes and migration

- Julia 1.12 or later is required.
- The ConvolvedDistributions extension and its `convolve_series` methods are removed.
  Convolve a regular interval-censored delay with a time series through ComposableRecurrences.jl 0.2.1 or later, whose `Convolution` reads the delay's masses.
- `get_dist` and `get_dist_recursive` are now methods of the shared EpiAwareADTools generics.
  They are still exported from this package, so `using CensoredDistributions` keeps working.
  `get_dist` on a `Product` returns a copy of its components.
- `Weighted` gains a `ValueSupport` type parameter, so a weighted discrete law keeps its support.
  Code that matches on all of `Weighted`'s type parameters needs the extra one.

- `PrimaryCensored` is now a thin wrapper over `ConvolvedDistributions.Convolved((primary_event, dist))`, which does all evaluation.
  ConvolvedDistributions is a hard dependency.
- Removed with no replacement in this package: `primarycensored_cdf`, `primarycensored_logcdf` and `primarycensored_uniform_cdf_formula`.
  New closed forms belong in ConvolvedDistributions as `convolved_cdf` methods.
- Removed: the local `Convolved` type and `convolve_distributions`; use `ConvolvedDistributions.convolved`.
- Removed: `GaussLegendre`, `integrate`, `gl_integrate` and the Integrals.jl extension; use `ConvolvedDistributions.GaussLegendre`, and load Integrals.jl to pass an Integrals.jl solver.
- Removed: the deprecated `force_numeric` keyword; pass `method = NumericSolver()`.
- `AnalyticalSolver`, `NumericSolver` and `AbstractSolverMethod` are ConvolvedDistributions' types, re-exported here.
- The `method` field of `PrimaryCensored` is gone; read it with `CensoredDistributions.solver_method(d)`.
- `primary_censored` and `double_interval_censored` take a `solver` keyword that sets the quadrature payload of the default `AnalyticalSolver`; pass either `method` or `solver`.
- Numerical results change slightly: the density is the exact closed form rather than a finite difference, quantiles are more accurate, far upper tails of `ccdf` resolve instead of rounding to zero, and Float32 inputs on the analytic path return Float32.

### New

- Public accessors for extensions in other packages: `interval_width`, `is_regular_intervals`, `boundaries`, `get_primary_event` and `solver_method`.
- `weight` accepts duck-typed inner laws, returns `d` from `weight(d, nothing)`, and handles products that mix continuous and discrete weighted laws.

## v0.1.0 - Initial Release

CensoredDistributions.jl extends Distributions.jl to support primary event
censoring and interval censoring, enabling modelling of scenarios where
observation times are subject to various forms of censoring and truncation.

### Core functionality

**Distribution Constructors**
- `primary_censored(dist, primary_event)`: Creates primary event censored
  distributions where an initiating event occurs within a time window, then
  experiences a delay
- `interval_censored(dist, interval)`: Creates interval censored distributions
  for continuous values observed only within discrete intervals (regular or
  arbitrary intervals)
- `double_interval_censored(dist; kwargs...)`: Combines primary event
  censoring, optional truncation, and optional secondary interval censoring
  in an appropriate mathematical sequence

**Distribution Types**
- `PrimaryCensored{D, P}`: Wraps delay distribution `D` with primary event
  distribution `P`
- `IntervalCensored{D, T}`: Wraps continuous distribution `D` with interval
  boundaries of type `T`
- `DoubleIntervalCensored`: Composition of multiple censoring mechanisms

**Extensible CDF Method**
- `primarycensored_cdf()`: User-extensible method for computing CDFs of
  primary censored distributions with analytical solutions for common
  distribution pairs

**Utility Functions**
- `weight(dist, weights)`: Creates weighted distributions for efficient
  likelihood computation

### Distributions.jl interface

Partial implementation of Distributions.jl interface including:
- `pdf`, `logpdf`: Probability density functions
- `cdf`, `logcdf`: Cumulative distribution functions
- `quantile`: Inverse CDF (where analytically tractable)
- `rand`: Random number generation
- `minimum`, `maximum`, `insupport`: Support queries
- `mean`, `var`, `std`: Moments (where analytically tractable)

### Migration from primarycensored R package

CensoredDistributions.jl provides a Julia-native implementation with enhanced
functionality compared to the primarycensored R package:

**Function Mapping**
- R's `dprimarycensored()` → Julia's `pdf(primary_censored(...))`
- R's `pprimarycensored()` → Julia's `cdf(primary_censored(...))`
- R's `qprimarycensored()` → Julia's `quantile(primary_censored(...))`
- R's `rprimarycensored()` → Julia's `rand(primary_censored(...))`

**Parameter Differences**
- Primary event window: Use `primary_event = Uniform(0, pwindow)` instead of
  R's `pwindow` parameter
- Solver selection: Configure via `solver` keyword instead of R's
  integration method parameters
- Truncation: Apply via `truncated()` from Distributions.jl or use
  `double_interval_censored()` convenience function


### Contributors

- Sam Abbott ([@seabbs](https://github.com/seabbs))
- Damon Bayer ([@damonbayer](https://github.com/damonbayer))
- Sam Brand ([@sambrand](https://github.com/sambrand))
- Michael DeWitt ([@dewittpe](https://github.com/dewittpe))
- Joseph Lemaitre
