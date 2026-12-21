# [Getting started](@id getting-started)

This page introduces the main functions and ideas in `CensoredDistributions`.
The sidebar lists the tutorials and the FAQ.

# Introduction

A delay distribution describes the time between two events, such as infection and symptom onset.
Observed delays are rarely exact, for three reasons:

- **Primary event censoring**: the first event is only known to lie in an interval, often a day.
- **Secondary event censoring**: the second event is also only known to lie in an interval.
- **Truncation**: delays longer than the time since the first event are not yet observed.

When both events are censored we call this double interval censoring.
Ignoring these effects biases estimates of the delay distribution.
`CensoredDistributions` builds distributions that include them, so a model can be fitted to the data as observed.

This page sets out the maths, shows the key functions and points to where to learn more.

## Packages used in this getting started guide

## Loading the packages

```@example getting-started
# Import the package
using CensoredDistributions
using Distributions
using Random
using CairoMakie
using AlgebraOfGraphics
using DataFramesMeta

# Set the seed for reproducibility
Random.seed!(123)
```

## Primary event censoring

The mathematical formulation for primary event censoring involves several key steps:

1. **Primary event times** ($p$) are generated from a specified primary event distribution, in this case uniform between 0 and 1:

```@example getting-started
primary_event = Uniform(0, 1)
```

2. **Delays** ($d$) are generated from a specified delay distribution, here a log-normal:

```@example getting-started
dist = LogNormal(1.5, 0.75)
```

This corresponds to: $d \sim \text{LogNormal}(1.5, 0.75), \quad d \geq 0$

```@example getting-started
x = 0:0.01:15
df_pdf = DataFrame(x = x, pdf = pdf.(dist, x))
draw(data(df_pdf) * mapping(:x, :pdf) * visual(Lines))
```

3. **Total delays** ($t$) are calculated by adding the primary event times and delays: $t = p + d$

Now we combine these two distributions to create a primary censored distribution:

```@example getting-started
prim_dist = primary_censored(dist, primary_event)
```

The primary event censored cumulative distribution function (CDF) is given by:

$$F_{\text{cens}}(q) = \int_{0}^{1} F(q - p) \cdot f_{\text{primary}}(p) \, dp$$

where $F$ is the CDF of the delay distribution and $f_{\text{primary}}$ is the PDF of the primary event times.

For theory explained in more detail, see the [primary_censored](https://primarycensored.epinowcast.org/dev/articles/primarycensored.html) documentation.

We can now generate a random sample from the primary distribution

```@example getting-started
Random.seed!(123)
rand(prim_dist, 10)
```

and plot the CDF compared to the unmodified distribution.

```@example getting-started
x = 0:0.01:15
df_cdf = vcat(
    DataFrame(x = x, cdf = cdf.(dist, x),
        Distribution = "Uncensored"),
    DataFrame(x = x, cdf = cdf.(prim_dist, x),
        Distribution = "Primary censored")
)
draw(
    data(df_cdf) *
    mapping(:x, :cdf, color = :Distribution) *
    visual(Lines)
)
```

## Truncation

Truncation is applied to ensure delays are within the specified range $[0, D]$, where $D$ is the maximum observable delay.
This step filters out delays longer than the observation time:

$$t_{\text{truncated}} = \{t \mid 0 \leq t < D\}$$

If the maximum delay $D$ is finite, the CDF is normalised by dividing by $F_{\text{cens}}(D)$:

$$F_{\text{cens,norm}}(q) = \frac{F_{\text{cens}}(q)}{F_{\text{cens}}(D)}$$

We can apply truncation using the normal `truncated` function from `Distributions.jl`:

```@example getting-started
trunc_prim_dist = truncated(prim_dist, upper=10)
```

We can again sample from the distribution

```@example getting-started
Random.seed!(123)
rand(trunc_prim_dist, 10)
```

or plot the CDFs of the different distributions:

```@example getting-started
x = 0:0.01:15
df_cdf2 = vcat(
    DataFrame(x = x, cdf = cdf.(dist, x),
        Distribution = "Uncensored"),
    DataFrame(x = x, cdf = cdf.(prim_dist, x),
        Distribution = "Primary censored"),
    DataFrame(x = x, cdf = cdf.(trunc_prim_dist, x),
        Distribution = "Truncated and primary censored")
)
draw(
    data(df_cdf2) *
    mapping(:x, :cdf, color = :Distribution) *
    visual(Lines)
)
```

## Secondary interval censoring

We can now apply secondary interval censoring using the `interval_censored` function.
This censors observations to fall within specified intervals.

The secondary event censoring process rounds the truncated delays to the nearest secondary event window ($\text{swindow}$):

$$t_{\text{valid}} = \lfloor \frac{t_{\text{truncated}}}{\text{swindow}} \rfloor \times \text{swindow}$$

For discrete data or when working with specific time windows (such as daily reporting delays), this step is particularly important.
The primary event censored probability mass function (PMF), $f_{\text{cens}}(d)$, accounts for this secondary event censoring and is given by:

$$f_{\text{cens}}(d) = F_{\text{cens}}(d + \text{swindow}) - F_{\text{cens}}(d)$$

where $F_{\text{cens}}$ is the potentially right truncated primary event censored CDF and $\text{swindow}$ is the secondary event window.

```@example getting-started
int_censored_dist = interval_censored(trunc_prim_dist, 1)
```

Again we can sample from the distribution.

```@example getting-started
Random.seed!(123)
rand(int_censored_dist, 10)
```

or plot the CDFs of the different distributions.

```@example getting-started
x = 0:0.01:15
df_cdf3 = vcat(
    DataFrame(x = x, cdf = cdf.(dist, x),
        Distribution = "Uncensored"),
    DataFrame(x = x, cdf = cdf.(prim_dist, x),
        Distribution = "Primary censored"),
    DataFrame(x = x, cdf = cdf.(trunc_prim_dist, x),
        Distribution = "Truncated and primary censored"),
    DataFrame(x = x, cdf = cdf.(int_censored_dist, x),
        Distribution =
            "Truncated, primary censored, and interval censored")
)
draw(
    data(df_cdf3) *
    mapping(:x, :cdf, color = :Distribution) *
    visual(Lines)
)
```

Neither the primary censored nor the interval censored distributions match the true distribution due to the censoring effects and truncation at the maximum observable delay, which biases both observed distributions towards shorter delays.

## Convenience function: `double_interval_censored`

For common workflows involving the complete pipeline of primary censoring, truncation, and secondary interval censoring, the package provides a convenient `double_interval_censored` function that applies all transformations in the correct order (primary censoring → truncation → interval censoring):

```@example getting-started
# This is equivalent to the step-by-step approach above
double_censored_dist = double_interval_censored(
    Gamma(2, 1), Uniform(0, 1); upper=8, interval=2
)
```

As with all the other functions, we can sample from the distribution

```@example getting-started
Random.seed!(123)
rand(double_censored_dist, 10)
```

or do any of the other common distribution operations.

## Marginal and latent event-time forms

By default a censored delay is *marginal*, with each within-window primary event time integrated out inside the likelihood, leaving only the delay parameters to infer.
The package also provides a *latent* form that instead treats the primary event times as model variables, drawn from [`PrimaryEvent`](@ref), the distribution of the primary event times, with the observed delays following [`PrimaryConditional`](@ref), their distribution given those primaries.
Both forms describe the same model and agree in expectation.
Prefer the marginal form for speed, and reach for the latent form when you want the per-record primary event times in the posterior.

Convert any censored delay to its latent form with [`CensoredDistributions.latent`](@ref).
A draw pairs the sampled primary event time with the observed delay it implies, as a labelled record:

```@example getting-started
latent_dist = CensoredDistributions.latent(double_censored_dist)

Random.seed!(123)
rand(latent_dist)
```

[`CensoredDistributions.marginal`](@ref) inverts this to recover the marginal distribution.
See [the latent section](@ref "Fitting the same model in latent form") of the Fitting with Turing.jl tutorial.

## Key package features

In addition to these main functions, the package also includes:

- **Distributions.jl integration:** Full compatibility with the Distributions.jl ecosystem, supporting all standard distribution methods (`pdf`, `cdf`, `quantile`, `rand`, etc.).

- **Analytical solutions:** For common combinations of primary event and delay distributions (e.g., uniform primary events with gamma, lognormal, or Weibull delays), analytical solutions provide significant computational speedups compared to numerical integration.

- **Automatic differentiation compatibility:** Full support for automatic differentiation backends including ForwardDiff.jl, ReverseDiff.jl, Mooncake.jl, and Enzyme.jl for use in probabilistic programming and optimisation.

- **Type stability:** Efficient implementation with type-stable operations for high-performance computation.

## Learning more

For the other packages CensoredDistributions works with, see
[Related packages](../index.md) on the home page.

### [Tutorials](@id tutorials)

For more information on the package and its integration with other packages, see the tutorials in this getting started section:

- **[Analytical CDF solutions](analytical-primarycensored-cdfs.md)**: Understanding analytical solutions for common distribution pairs
- **[Fitting with Turing.jl](fitting-with-turing.md)**: Bayesian inference with censored distributions
- **[Exponentially tilted primary events](exponentially-tilted-primary-events.md)**: Understanding the impact of exponentially tilted primary events on primary event timing and the knock on impact to primary event censored distributions

### Methodological background

For methodological background on delay distributions and censoring methods, see:

- [park2024estimating](@cite) - Provides detailed mathematical foundations and methodological guidance for delay distribution estimation.

- [charniga2024best](@cite) - Offers best practices and practical advice when estimating delay distributions from real-world data.

- The [primarycensored R package documentation](https://primarycensored.epinowcast.org/dev/articles/primarycensored.html) provides additional theoretical context and examples.

## References

```@bibliography
```
