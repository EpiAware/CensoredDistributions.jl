# Public API — CensoredDistributions.jl

## `AbstractSolverMethod`


Abstract type for solver methods used in CDF computation.

Subtypes determine whether analytical solutions are preferred or
numerical integration is forced.

## `AnalyticalSolver`


Solver that attempts analytical solutions when available, falling back to numerical integration.

Stores a numerical integration solver for use when no analytical solution exists
for a given distribution pair.

## `Convolved`


Distribution of a sum of independent random variables (a convolution).

`Convolved` represents ``X = X_1 + X_2 + \dots + X_n`` where the
``X_i`` are independent univariate distributions. It is the keystone
primitive for multi-delay epidemiological models, where an observed
delay is the sum of several independent stages (e.g.
onset-to-death = onset-to-admission ``\oplus`` admission-to-death).

Components may have negative support (for example a `Normal` capturing
pre-symptomatic transmission timing); `minimum` and `maximum` are the
sums of the component supports, taking the value ``\pm\infty`` where a
component is unbounded.

# CDF computation

The CDF is computed by integrating one component out against the CDF of
the others:

```math
F_X(x) = \int F_{R}(x - t)\, f_{C}(t)\, \mathrm{d}t
```

where ``C`` is the last component (the integration variable) and ``R``
is the convolution of the remaining components. For more than two
components the remaining convolution is folded recursively.

Where an analytical convolution is available (`Distributions.convolve`
applies, e.g. `Normal`+`Normal`, equal-scale `Gamma`, equal-rate
`Exponential`) the two-component result is taken directly from the
convolved distribution unless `force_numeric` is set. All other cases use
AD-safe fixed-node Gauss-Legendre quadrature: the integral is mapped from
the fixed reference domain ``(-1, 1)`` onto the real bounds inside the
integrand and reduced as a bare weighted dot product (`gl_integrate`),
which lets every AD backend specialise on the integrand's own type so
component `Dual`s and tangents propagate.

The `force_numeric` field forces the numeric quadrature path even when an
analytic convolution exists, mirroring `primary_censored`; it is useful
for validation and debugging.

# See also
- [`convolve_distributions`](@ref): Constructor function

## `ExponentiallyTilted`


A continuous distribution on interval [min, max] with exponential tilting
controlled by parameter r. This distribution generalises the uniform
distribution by allowing exponential weighting of values within the interval.

# Mathematical Definition

The probability density function is:
```math
f(x) = \frac{r \exp(r(x - \text{min}))}{(\exp(r(\text{max} - \text{min})) - 1)}
```
for x ∈ [min, max] and r ≠ 0.

The cumulative distribution function is:
```math
F(x) = \frac{\exp(r(x - \text{min})) - 1}{\exp(r(\text{max} - \text{min})) - 1}
```
for x ∈ [min, max].

The quantile function (inverse CDF) is:
```math
F^{-1}(p) = \text{min} +
\frac{1}{r} \log\left(1 + p(\exp(r(\text{max} - \text{min})) - 1)\right)
```
for p ∈ [0, 1].

When r → 0, all functions reduce to the uniform distribution on [min, max].
- For r > 0: distribution is tilted towards higher values (increasing density)
- For r < 0: distribution is tilted towards lower values (decreasing density)



Create an exponentially tilted distribution.

An exponentially tilted distribution on interval [min, max] with growth rate r.
For r > 0, the distribution is tilted towards higher values; for r < 0, towards
lower values. When r ≈ 0, it approaches a uniform distribution.

# Examples
```julia
using CensoredDistributions, Distributions

# Exponentially increasing distribution
d1 = ExponentiallyTilted(0.0, 1.0, 2.0)
pdf(d1, 0.5)

# Nearly uniform distribution (small r)
d3 = ExponentiallyTilted(0.0, 1.0, 1e-10)
rand(d3, 5)
```

## `GaussLegendre`



Fixed-node Gauss-Legendre quadrature solver (the package default).

Integrates with a Gauss-Legendre rule of `n` nodes, evaluated as a bare
weighted dot product (see [`gl_integrate`](@ref)). The constant control
flow and the accumulator type being seeded from the integrand make this
the AD-safe default: every supported AD backend can differentiate through
it, unlike adaptive schemes whose node count depends on integrand values.

The reference nodes and weights are built once at construction and held on
the solver, so the differentiated hot path is a pure weighted sum with no
shared mutable state. This matters for trace-based reverse-mode backends
(Enzyme, ReverseDiff): resolving the rule through a mutated global cache
inside the integrand crashes Enzyme reverse, so the rule travels with the
solver instead.

`n = 64` is accurate to about `1e-13` on the smooth, density-weighted
integrands used in this package. This is the core default and needs no
heavy dependency. Load Integrals.jl and pass an Integrals.jl algorithm
(e.g. `QuadGKJL()`) when adaptive accuracy is wanted and AD is not.

# See also
- [`gl_integrate`](@ref): The underlying quadrature reduction.
- [`integrate`](@ref): The pluggable entry point dispatching on a solver.

## `IntervalCensored`



Interval-censored distribution where continuous values are observed only within
intervals.

Supports both:
- Regular intervals: fixed-width intervals (e.g., daily reporting)
- Arbitrary intervals: custom interval boundaries

## `NumericSolver`


Solver that always uses numerical integration.

Forces numerical computation even when analytical solutions are available,
useful for testing and validation.

The `solver` field contains the numerical integration solver to use.

## `PrimaryCensored`



Represents the distribution of observed delays when the primary event time is
subject to censoring.

The `dist` field contains the delay distribution from primary event to observation.
The `primary_event` field contains the primary event time distribution.
The `method` field determines computation strategy:
- `AnalyticalSolver`: Uses closed-form solutions when available (Gamma,
  LogNormal, Weibull with Uniform primary), falls back to numeric otherwise
- `NumericSolver`: Always uses quadrature integration

# See also
- [`primary_censored`](@ref): Constructor function
- [`primarycensored_cdf`](@ref): CDF computation with method dispatch

## `boundaries`


The interval boundaries of `d`.

Returns the interval width for regular intervals and the boundary vector for
arbitrary intervals, exactly as passed to [`interval_censored`](@ref).

# Examples
```julia
using CensoredDistributions, Distributions

d = interval_censored(Normal(40, 20), [0, 18, 65, 100])
CensoredDistributions.boundaries(d)
```

## `convolve_distributions`



Create the distribution of a sum of independent delays (a convolution).

Accepts either two or more positional component distributions, or a
single vector/tuple of components. Returns a [`Convolved`](@ref)
distribution.

# Arguments
- `components`: Two or more `UnivariateDistribution`s, or a vector/tuple
  of them.

# Keyword Arguments
- `force_numeric`: Force numeric quadrature even when an analytic
  convolution is available (default: `false`), mirroring
  `primary_censored`.

# Examples
```julia
using CensoredDistributions, Distributions

# Sum of two delays
d = convolve_distributions(Gamma(2.0, 1.0), LogNormal(1.5, 0.5))
cdf_at_5 = cdf(d, 5.0)

# Sum of three delays from a vector
d3 = convolve_distributions([Gamma(2.0, 1.0), Gamma(1.0, 1.0), Normal(0.0, 1.0)])
mean_sample = rand(d3)

# Force numeric quadrature even for an analytic pair
dn = convolve_distributions(Normal(0.0, 1.0), Normal(1.0, 2.0); force_numeric=true)
cdf_numeric = cdf(dn, 2.0)
```

# See also
- [`Convolved`](@ref): The distribution type

## `double_interval_censored`



Create a distribution that combines primary interval censoring, optional truncation, and optional secondary interval censoring in the correct order.

This is a convenience function that applies the following transformations in sequence:
1. Primary event censoring using `primary_censored(dist, primary_event)`
2. Truncation using `truncated(dist; lower=lower, upper=upper)` (if bounds are provided)
3. Secondary interval censoring using `interval_censored(dist, interval)` (if interval is provided)

The order of operations ensures mathematical correctness, particularly that truncation occurs before secondary interval censoring.

# Arguments
- `dist`: The delay distribution from primary event to observation

# Keyword Arguments
- `primary_event`: The primary event time distribution. Defaults to uniform distribution over [0, 1].
- `lower`: Lower truncation bound. If `nothing`, no lower truncation is applied.
- `upper`: Upper truncation bound (e.g., observation time `D`). If `nothing`, no upper truncation is applied.
- `interval`: Secondary censoring interval width (e.g., daily reporting). If `nothing`, no interval censoring is applied.
- `method`: Primary-censoring solver method, an [`AnalyticalSolver`](@ref) or [`NumericSolver`](@ref). Defaults to `AnalyticalSolver()`. Passing a concrete method keeps the return type concrete when the delay parameters are runtime values.
- `force_numeric`: Deprecated. Pass `method = NumericSolver()` instead.

# Returns
A composed distribution that can be used with all standard `Distributions.jl` methods (`rand`, `pdf`, `cdf`, etc.).

# Examples
```julia
using CensoredDistributions, Distributions

# Basic primary censoring only (uses default Uniform(0, 1))
dist1 = double_interval_censored(LogNormal(1.5, 0.75))

# Primary censoring + truncation
dist2 = double_interval_censored(LogNormal(1.5, 0.75); upper=10)

# Primary censoring + secondary interval censoring
dist3 = double_interval_censored(LogNormal(1.5, 0.75); interval=1)

# Full double interval censoring with truncation
dist4 = double_interval_censored(LogNormal(1.5, 0.75); upper=10, interval=1)

# Evaluate distribution functions and compute statistics
pdf_at_3 = pdf(dist4, 3.0)        # probability density at 3 days
cdf_at_7 = cdf(dist4, 7.0)        # P(X ≤ 7) with full censoring pipeline
ccdf_at_5 = ccdf(dist4, 5.0)      # survival function
q25 = quantile(dist4, 0.25)       # 25th percentile
median_delay = quantile(dist4, 0.5)  # median
q95 = quantile(dist4, 0.95)       # 95th percentile
samples = rand(dist4, 100)        # random samples

# Custom primary event distribution
dist5 = double_interval_censored(LogNormal(1.5, 0.75); primary_event=Uniform(0, 2))
```

# Mathematical Background
This function implements the complete workflow for handling censored delay distributions as described in [park2024estimating](@cite) and [charniga2024best](@cite):

1. **Primary censoring**: Accounts for uncertainty in the primary event timing
2. **Truncation**: Handles observation windows and finite study periods
3. **Secondary censoring**: Models interval censoring effects (e.g., daily reporting)

## `get_dist`


The delay distribution of a primary-censored distribution.

Returns the distribution of times from the primary event to observation.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1)))
```


The continuous distribution an interval-censored distribution discretises.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(interval_censored(Normal(5, 2), 1.0))
```


The component distributions of a convolved distribution, as a vector.

# Examples
```julia
using CensoredDistributions, Distributions

get_dist(convolve_distributions(Gamma(2, 1), LogNormal(0, 1)))
```

## `get_dist_recursive`

    get_dist_recursive(d)

The innermost base distribution beneath every wrapper of `d`.

This is the fixed point of [`get_dist`](@ref): it unwraps one layer at a time
until `get_dist` returns its argument.
When a layer unwraps to a vector of distributions, as a `Product` does, the
recursion is applied to each element and a vector is returned.
Wrapper packages only add a [`get_dist`](@ref) method for their own types.

# Arguments
- `d`: a distribution, or a wrapper around one.

# Examples
```jldoctest
using ConvolvedDistributions, Distributions

d = truncated(truncated(Gamma(2.0, 1.5); upper = 8.0); upper = 4.0)
ConvolvedDistributions.get_dist_recursive(d) == Gamma(2.0, 1.5)

# output

true
```

## `get_primary_event`


The primary event time distribution of `d`.

# Examples
```julia
using CensoredDistributions, Distributions

d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
CensoredDistributions.get_primary_event(d)
```

## `gl_integrate`



Integrate a scalar function `f` over `[lo, hi]` by fixed-node
Gauss-Legendre quadrature.

The reference domain `[-1, 1]` is mapped onto `[lo, hi]` inside the
integrand and the result reduced as a weighted dot product, so the
accumulator's element type is taken from the integrand and AD `Dual`s and
tangents propagate. Returns a typed zero when `hi <= lo`.

# Arguments
- `f`: The scalar integrand.
- `lo`: Lower integration bound.
- `hi`: Upper integration bound.
- `rule`: Gauss-Legendre rule to use (default: the 192-node convolution
  rule).

# Examples
```julia
using CensoredDistributions

# Integrate x^2 over [0, 1] (exact value 1/3)
approx = CensoredDistributions.gl_integrate(x -> x^2, 0.0, 1.0)
```

# See also
- [`GaussLegendre`](@ref): The default solver wrapping this rule.
- [`integrate`](@ref): The pluggable entry point.

## `integrate`



Integrate a scalar function `f` over `[lower, upper]` using `solver`.

This is the pluggable integration entry point: every integral in the
package calls `integrate`, dispatching on the solver type. The default
[`GaussLegendre`](@ref) solver routes to [`gl_integrate`](@ref). Loading
the optional Integrals.jl extension adds a method for Integrals.jl
algorithms (e.g. `QuadGKJL()`), which builds an `IntegralProblem` and
calls `solve`.

# Arguments
- `solver`: The integration backend. `GaussLegendre` by default; any
  Integrals.jl algorithm when that extension is loaded.
- `f`: The scalar integrand.
- `lower`: Lower integration bound.
- `upper`: Upper integration bound.

# Examples
```julia
using CensoredDistributions

solver = CensoredDistributions.GaussLegendre(; n = 64)
approx = CensoredDistributions.integrate(solver, x -> x^2, 0.0, 1.0)
```

# See also
- [`GaussLegendre`](@ref): The default solver.
- [`gl_integrate`](@ref): The default quadrature reduction.

## `interval_censored`



Construct an interval-censored distribution with regular intervals.

Creates a distribution where observations are censored to regular intervals of
width `interval`, starting from 0. For example, with `interval=1`, observations
fall into [0,1), [1,2), [2,3), etc.

# Arguments
- `dist`: The underlying continuous distribution
- `interval`: Width of regular intervals (must be positive)

# Examples
```julia
using CensoredDistributions, Distributions

# Daily reporting intervals
d = interval_censored(Normal(5, 2), 1.0)

# Evaluate distribution functions
pdf_at_5 = pdf(d, 5.0)      # probability mass at interval containing 5
q25 = quantile(d, 0.25)     # 25th percentile (interval boundary)
```



Construct an interval-censored distribution with arbitrary intervals.

Creates a distribution where observations are censored to specified intervals
defined by the boundaries. For example, with `boundaries=[0, 2, 5, 10]`,
observations fall into [0,2), [2,5), or [5,10).

# Arguments
- `dist`: The underlying continuous distribution
- `boundaries`: Vector of interval boundaries (must be sorted and strictly increasing, minimum length 2)

# Examples
```julia
using CensoredDistributions, Distributions

# Age groups: 0-18, 18-65, 65+
age_dist = interval_censored(Normal(40, 20), [0, 18, 65, 100])
q75 = quantile(age_dist, 0.75)     # 75th percentile (boundary value)
```

## `interval_width`


The width of the regular intervals `d` censors to.

Only defined when [`is_regular_intervals`](@ref) is `true`.

# Examples
```julia
using CensoredDistributions, Distributions

d = interval_censored(Normal(5, 2), 0.5)
CensoredDistributions.interval_width(d)
```

## `is_regular_intervals`


Whether `d` censors to regular intervals of a fixed width.

Returns `true` when `d` was built from a single interval width and `false` when
it was built from a vector of boundaries.

# Examples
```julia
using CensoredDistributions, Distributions

d = interval_censored(Normal(5, 2), 1.0)
CensoredDistributions.is_regular_intervals(d)
```

## `primary_censored`



Create a primary event censored distribution.

Models a process where a primary event occurs within a censoring window,
followed by a delay. The primary event time is not observed directly but is
known to fall within the censoring distribution's support. The observed time is
the sum of the primary event time and the delay.

# Method Selection

The CDF computation is handled by `primarycensored_cdf`, which dispatches on
the `method`:
- [`AnalyticalSolver`](@ref) (the default): closed-form solutions for these
  distribution pairs with Uniform primary events, falling back to numeric
  quadrature otherwise:
  - `Gamma` delay distribution
  - `LogNormal` delay distribution
  - `Weibull` delay distribution
- [`NumericSolver`](@ref): always uses quadrature integration, which may be
  necessary for certain AD backends or when debugging.

Passing the solver method as a concrete object keeps the return type concrete
even when the delay parameters are runtime values (e.g. inside a probabilistic
model), so it is preferred over the deprecated `force_numeric` flag.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The distribution of primary event times within the window

# Keyword Arguments
- `method`: The solver method, an [`AnalyticalSolver`](@ref) or
  [`NumericSolver`](@ref). Defaults to `AnalyticalSolver()`. Each takes an
  optional quadrature solver, e.g. `NumericSolver(QuadGKJL())`.
- `solver`: Quadrature solver used when `method` is not given (default:
  `GaussLegendre(; n = 64)`, AD-friendly; pass `QuadGKJL()` for adaptive
  accuracy).
- `force_numeric`: Deprecated. Pass `method = NumericSolver()` instead.

This is useful for modeling:
- Infection-to-symptom onset times when infection time is uncertain
- Exposure-to-outcome delays with uncertain exposure timing
- Any process where the initiating event time has uncertainty

# Examples
```julia
using CensoredDistributions, Distributions

# Incubation period (delay) with uncertain infection time (primary event)
incubation = LogNormal(1.5, 0.75)  # Delay distribution
infection_window = Uniform(0, 1)    # Daily infection window
d = primary_censored(incubation, infection_window)

# Evaluate distribution functions
pdf_at_2 = pdf(d, 2.0)    # probability density at 2 days
cdf_at_5 = cdf(d, 5.0)    # cumulative probability by 5 days
q50 = quantile(d, 0.5)    # median

# Force numeric integration for debugging or AD compatibility
d_numeric = primary_censored(incubation, infection_window;
    method = NumericSolver())
```

# See also
- [`primarycensored_cdf`](@ref): The underlying CDF computation with method dispatch



Create a primary event censored distribution with keyword arguments.

This is a convenience version of `primary_censored` that uses keyword arguments
for consistency with `double_interval_censored`. The primary event distribution
defaults to `Uniform(0, 1)`.

# Examples
```julia
using CensoredDistributions, Distributions

# Using default Uniform(0, 1) primary event
d1 = primary_censored(LogNormal(1.5, 0.75))

# Custom primary event distribution
d2 = primary_censored(LogNormal(1.5, 0.75); primary_event=Uniform(0, 2))
```

## `primarycensored_cdf`


Compute the CDF of a primary event censored distribution.

Dispatches to either analytical or numerical implementation based on the solver method.
Analytical solutions are available for specific distribution pairs with Uniform primary events.
Use `methods(primarycensored_cdf)` to see all available analytical implementations.

For distribution pairs without analytical solutions, numerical integration is used automatically
when called with an `AnalyticalSolver`. Use `NumericSolver` to force numerical integration
even when analytical solutions exist (useful for testing and validation).

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The primary event time distribution
- `x`: Evaluation point for the CDF
- `method`: Solver method (`AnalyticalSolver` or `NumericSolver`)

# Returns
The cumulative probability P(X ≤ x) where X is the observed delay time.

# Examples
```julia
using CensoredDistributions, Distributions

# Analytical solution for Gamma with Uniform primary event. The default
# `GaussLegendre` solver is the numeric fallback.
gamma_dist = Gamma(2.0, 1.5)
primary_uniform = Uniform(0, 2)
analytical_method = AnalyticalSolver()

cdf_val = primarycensored_cdf(gamma_dist, primary_uniform, 3.0, analytical_method)

# Force numerical integration
numeric_method = NumericSolver()
cdf_numeric = primarycensored_cdf(gamma_dist, primary_uniform, 3.0, numeric_method)
```

For improved accuracy, load Integrals.jl and pass an Integrals.jl
algorithm (e.g. `NumericSolver(QuadGKJL())`).


Generic fallback implementation for AnalyticalSolver.

When no specific analytical solution is available for a distribution pair,
this method falls back to numerical integration using the solver stored
in the AnalyticalSolver.

Specific analytical implementations exist for:
- Gamma delay with Uniform primary event
- LogNormal delay with Uniform primary event
- Weibull delay with Uniform primary event

For all other distribution pairs, numerical integration is used automatically.


Numerical CDF implementation for primary event censored distributions.

Computes the CDF using numerical integration when no analytical solution is available.
The integral computed is:
```math
F_{S+}(x) = \int_{\max(x-u_{\max}, s_{\min})}^{x-u_{\min}} F_S(u) f_U(x-u) du
```
where F_S is the delay distribution CDF, f_U is the primary event distribution PDF,
u_min and u_max are the primary event bounds, and s_min is the delay minimum.

Handles edge cases and uses the solver stored in the NumericSolver method.



Analytical CDF for Gamma delay with Uniform primary event distribution.

Partial first moment is ``M_T(t) = k\theta \cdot F_T(t; k+1, \theta)``. See the
[primarycensored R package](https://primarycensored.epinowcast.org/articles/analytic-solutions.html)
for the derivation.

``F_T(\cdot; k+1, \theta)`` is obtained from ``F_T(\cdot; k, \theta)`` via the
recursion ``P(k+1, y) = P(k, y) - y^k e^{-y} / \Gamma(k+1)``, halving the
number of hypergeometric evaluations. `y^k` and `inv(Γ(k+1))` are shared
between ``F_T`` and ``M_T`` at each endpoint.



Analytical CDF for LogNormal delay with Uniform primary event distribution.

Partial first moment is
``M_T(t) = e^{\mu + \sigma^2/2} \cdot F_T(t;\, \mu + \sigma^2,\, \sigma)``,
i.e. the mean times the CDF of the parameter-shifted LogNormal. See the
[primarycensored R package](https://primarycensored.epinowcast.org/articles/analytic-solutions.html)
for the derivation.



Analytical CDF for Weibull delay with Uniform primary event distribution.

Partial first moment is ``M_T(t) = \lambda \cdot g(t)`` where
``g(t) = \gamma(1 + 1/k, (t/\lambda)^k)`` is the lower incomplete gamma
helper. See the
[primarycensored R package](https://primarycensored.epinowcast.org/articles/analytic-solutions.html)
for the derivation.

## `primarycensored_logcdf`



Compute the log CDF of a primary event censored distribution.

Dispatches to either analytical or numerical implementation based on the solver method.
Computes log(CDF) with appropriate handling for edge cases where CDF = 0.
Returns -Inf when the probability is zero or when numerical issues occur.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The primary event time distribution
- `x`: Evaluation point for the log CDF
- `method`: Solver method (`AnalyticalSolver` or `NumericSolver`)

# Examples
```julia
using CensoredDistributions, Distributions

# Create a Gamma delay with uniform primary event
dist = Gamma(2.0, 1.5)
primary_event = Uniform(0.0, 3.0)
method = AnalyticalSolver(nothing)

# Compute log CDF at x = 5.0
log_prob = primarycensored_logcdf(dist, primary_event, 5.0, method)
```

# See also
- [`primarycensored_cdf`](@ref): The underlying CDF computation
- [`cdf`](@ref): Interface method for PrimaryCensored distributions
- [`logcdf`](@ref): Interface method for PrimaryCensored distributions

## `primarycensored_uniform_cdf_formula`


Direct CDF form of the primary-event-censored distribution **when the
primary event distribution is `Uniform`**. The ``1/w_P`` normalisation drops
out cleanly because ``f_U = 1/w_P`` is constant over the support; non-Uniform
primaries do not produce this closed form and must be handled separately.

Derived by integration by parts on the partial expectation:

```math
F_{S+}(d) = \frac{d \, F_T(d) - q \, F_T(q) - (M_T(d) - M_T(q))}{w_P}
```

where ``d = x - u_{\min}``, ``q = \max(d - w_P, 0)``, ``w_P`` is the primary
window width, ``F_T`` is the delay CDF, and ``M_T(t) = \int_0^t u \, f_T(u) \, du``
is the partial first moment of the delay.

This helper is the shared arithmetic shape of the three built-in analytical
pairs (Gamma / LogNormal / Weibull + Uniform) and is exposed as public (but
not exported) API so that downstream code can add its own
`primarycensored_cdf(::MyDelay, ::Uniform, x, ::AnalyticalSolver)` method
without re-deriving the formula. Supply ``M_T`` in whatever closed form the
delay distribution admits - for the built-ins:

- Gamma: ``M_T(t) = k\theta \cdot F_T(t; k+1, \theta)``.
- LogNormal: ``M_T(t) = e^{\mu + \sigma^2/2} \cdot F_T(t; \mu + \sigma^2, \sigma)``.
- Weibull: ``M_T(t) = \lambda \cdot \gamma(1 + 1/k, (t/\lambda)^k)``.

When `q` is clamped to 0 (i.e. ``d \le w_P``), pass `F_T_q = 0` and
`M_T_q = 0`; both terms drop out cleanly.

# Arguments

- `d::Real`: Primary-event-adjusted evaluation point (`x - u_{min}`).
- `q::Real`: Lower integration endpoint, `max(d - w_P, 0)`.
- `F_T_d::Real`: Delay CDF at `d`, `F_T(d)`.
- `F_T_q::Real`: Delay CDF at `q`, `F_T(q)` (pass `0` when `q = 0`).
- `M_T_d::Real`: Partial first moment at `d`, `M_T(d)`.
- `M_T_q::Real`: Partial first moment at `q`, `M_T(q)` (pass `0` when `q = 0`).
- `pwindow::Real`: Primary window width `w_P`.

# Returns

The primary-censored CDF `F_{S+}(x)`.

# Example

Reproduces the built-in Gamma analytical pair from first principles:

```julia
using CensoredDistributions, Distributions

dist = Gamma(2.0, 1.5)
primary = Uniform(0.0, 1.0)
x = 3.0

pmin = minimum(primary)
pwindow = maximum(primary) - pmin
d_adj = x - pmin
q = max(d_adj - pwindow, 0.0)

# F_T at the two endpoints
F_T_d = cdf(dist, d_adj)
F_T_q = q > 0 ? cdf(dist, q) : 0.0

# Gamma partial first moment: M_T(t) = kθ · F_T(t; k+1, θ)
k = shape(dist); θ = scale(dist); E_T = k * θ
dist_kp1 = Gamma(k + 1, θ)
M_T_d = E_T * cdf(dist_kp1, d_adj)
M_T_q = q > 0 ? E_T * cdf(dist_kp1, q) : 0.0

CensoredDistributions.primarycensored_uniform_cdf_formula(
    d_adj, q, F_T_d, F_T_q, M_T_d, M_T_q, pwindow)
```

## `solver_method`


The solver method `d` uses to compute its CDF.

Returns an [`AnalyticalSolver`](@ref) or a [`NumericSolver`](@ref).

# Examples
```julia
using CensoredDistributions, Distributions

d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
CensoredDistributions.solver_method(d)
```
