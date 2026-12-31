# Getting started

Welcome to the `CensoredDistributions` documentation! This section is designed to help you get started with the package. It includes a quickstart guide, frequently asked questions (FAQ) section, and tutorials that will help you get started with `CensoredDistributions` for specific tasks. See the sidebar for the list of topics.

# Introduction

Delay distributions play a crucial role in various fields, including epidemiology, reliability analysis, and survival analysis. These distributions describe the time between two events of interest, such as the incubation period of a disease or the time to failure of a component. Accurately estimating and calculating these distributions is essential for understanding the underlying processes and making informed decisions.

The estimation of delay distributions often faces the following challenges:
- **Primary event within interval censoring**: The primary event (e.g., exposure to a pathogen or the start of a process) is often observed with some degree of interval censoring. This means that the exact time of the event is not known, but rather, it is known to have occurred within a certain time interval, commonly a day.

As a result, any distribution based on these primary events is a combination of the underlying true distribution and the censoring distribution.
- **Truncation**: The observation of delay distributions is often conditioned on the occurrence of the secondary event. This leads to a truncation of the observed distribution, as delays longer than the observation time are not captured in the data.

Consequently, the observed distribution is a combination of the underlying true distribution, the censoring distribution, and the observation time.
- **Secondary event within interval censoring**: The secondary event (e.g., symptom onset or the end of a process) is also frequently observed with within an interval.

This additional layer of censoring further complicates the estimation of the delay distribution.
- **Double event within interval censoring** Both the primary and secondary events are censored so that we know they occurred in an interval but not precisely when.

The `CensoredDistributions.jl` package aims to address these challenges by providing tools to manipulate primary censored delay distributions and to extend these distributions to account for both truncation and secondary event censoring. By accounting for the censoring and truncation present in the data, the package enables more accurate estimation and use of the underlying true distribution.

In this quickstart, we will provide a quick introduction to the main functions and concepts in the `CensoredDistributions.jl` package. We will cover the mathematical formulation of the problem, demonstrate the usage of the key functions, and provide signposting on how to learn more.

## Packages used in this getting started guide

## Loading the packages

```julia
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

```ansi
Random.TaskLocalRNG()
```

## Primary event censoring

The mathematical formulation for primary event censoring involves several key steps:
1. **Primary event times** ($p$) are generated from a specified primary event distribution, in this case uniform between 0 and 1:

```julia
primary_event = Uniform(0, 1)
```

```ansi
Uniform distribution
Parameters:
  a = 0.0
  b = 1.0
```

1. **Delays** ($d$) are generated from a specified delay distribution, here a log-normal:

```julia
dist = LogNormal(1.5, 0.75)
```

```ansi
LogNormal distribution
Parameters:
  μ = 1.5
  σ = 0.75
```

This corresponds to: $d \sim \text{LogNormal}(1.5, 0.75), \quad d \geq 0$

```julia
x = 0:0.01:15
df_pdf = DataFrame(x = x, pdf = pdf.(dist, x))
draw(data(df_pdf) * mapping(:x, :pdf) * visual(Lines))
```

![](rvuuijx.png){width=600px height=450px}
1. **Total delays** ($t$) are calculated by adding the primary event times and delays: $t = p + d$

Now we combine these two distributions to create a primary censored distribution:

```julia
prim_dist = primary_censored(dist, primary_event)
```

```ansi
PrimaryCensored distribution
Parameters:
  dist          = LogNormal(1.5, 0.75)
  primary_event = Uniform(0.0, 1.0)
  method        = AnalyticalSolver{CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}}(CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}(64, CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}([-0.9993050417357722, -0.9963401167719553, -0.9910133714767443, -0.983336253884626, -0.973326827789911, -0.9610087996520538, -0.9464113748584028, -0.9295691721319396, -0.9105221370785028, -0.8893154459951141  …  0.8893154459951141, 0.9105221370785028, 0.9295691721319396, 0.9464113748584028, 0.9610087996520538, 0.973326827789911, 0.983336253884626, 0.9910133714767443, 0.9963401167719553, 0.9993050417357722], [0.0017832807216964326, 0.004147033260562467, 0.006504457968978363, 0.008846759826363949, 0.011168139460131126, 0.013463047896718644, 0.01572603047602472, 0.01795171577569734, 0.020134823153530212, 0.02227017380838325  …  0.02227017380838325, 0.020134823153530212, 0.01795171577569734, 0.01572603047602472, 0.013463047896718644, 0.011168139460131126, 0.008846759826363949, 0.006504457968978363, 0.004147033260562467, 0.0017832807216964326])))
```

The primary event censored cumulative distribution function (CDF) is given by:

$$F_{\text{cens}}(q) = \int_{0}^{1} F(q - p) \cdot f_{\text{primary}}(p) \, dp$$

where $F$ is the CDF of the delay distribution and $f_{\text{primary}}$ is the PDF of the primary event times.

For theory explained in more detail, see the [primary_censored](https://primarycensored.epinowcast.org/dev/articles/primarycensored.html) documentation.

We can now generate a random sample from the primary distribution

```julia
Random.seed!(123)
rand(prim_dist, 10)
```

```ansi
10-element Vector{Float64}:
 3.3481078967458373
 1.5170794868185762
 6.8735941017127296
 5.692020454408029
 1.9657573450482368
 7.8291474033596895
 4.698045223247449
 7.605147128720719
 5.804377720321878
 6.842209549861345
```

and plot the CDF compared to the unmodified distribution.

```julia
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

![](nhoivgf.png){width=600px height=450px}

## Truncation

Truncation is applied to ensure delays are within the specified range $[0, D]$, where $D$ is the maximum observable delay. This step filters out delays longer than the observation time:

$$t_{\text{truncated}} = \{t \mid 0 \leq t < D\}$$

If the maximum delay $D$ is finite, the CDF is normalised by dividing by $F_{\text{cens}}(D)$:

$$F_{\text{cens,norm}}(q) = \frac{F_{\text{cens}}(q)}{F_{\text{cens}}(D)}$$

We can apply truncation using the normal `truncated` function from `Distributions.jl`:

```julia
trunc_prim_dist = truncated(prim_dist, upper=10)
```

```ansi
Truncated PrimaryCensored distribution
Parameters:
  dist          = LogNormal(1.5, 0.75)
  primary_event = Uniform(0.0, 1.0)
  method        = AnalyticalSolver{CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}}(CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}(64, CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}([-0.9993050417357722, -0.9963401167719553, -0.9910133714767443, -0.983336253884626, -0.973326827789911, -0.9610087996520538, -0.9464113748584028, -0.9295691721319396, -0.9105221370785028, -0.8893154459951141  …  0.8893154459951141, 0.9105221370785028, 0.9295691721319396, 0.9464113748584028, 0.9610087996520538, 0.973326827789911, 0.983336253884626, 0.9910133714767443, 0.9963401167719553, 0.9993050417357722], [0.0017832807216964326, 0.004147033260562467, 0.006504457968978363, 0.008846759826363949, 0.011168139460131126, 0.013463047896718644, 0.01572603047602472, 0.01795171577569734, 0.020134823153530212, 0.02227017380838325  …  0.02227017380838325, 0.020134823153530212, 0.01795171577569734, 0.01572603047602472, 0.013463047896718644, 0.011168139460131126, 0.008846759826363949, 0.006504457968978363, 0.004147033260562467, 0.0017832807216964326])))
Truncation:
  upper = 10.0
```

We can again sample from the distribution

```julia
Random.seed!(123)
rand(trunc_prim_dist, 10)
```

```ansi
10-element Vector{Float64}:
 3.3481078967458373
 1.5170794868185762
 6.8735941017127296
 5.692020454408029
 1.9657573450482368
 7.8291474033596895
 4.698045223247449
 7.605147128720719
 5.804377720321878
 6.842209549861345
```

or plot the CDFs of the different distributions:

```julia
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

![](rbdtkpj.png){width=600px height=450px}

## Secondary interval censoring

We can now apply secondary interval censoring using the `interval_censored` function. This censors observations to fall within specified intervals.

The secondary event censoring process rounds the truncated delays to the nearest secondary event window ($\text{swindow}$):

$$t_{\text{valid}} = \lfloor \frac{t_{\text{truncated}}}{\text{swindow}} \rfloor \times \text{swindow}$$

For discrete data or when working with specific time windows (such as daily reporting delays), this step is particularly important. The primary event censored probability mass function (PMF), $f_{\text{cens}}(d)$, accounts for this secondary event censoring and is given by:

$$f_{\text{cens}}(d) = F_{\text{cens}}(d + \text{swindow}) - F_{\text{cens}}(d)$$

where $F_{\text{cens}}$ is the potentially right truncated primary event censored CDF and $\text{swindow}$ is the secondary event window.

```julia
int_censored_dist = interval_censored(trunc_prim_dist, 1)
```

```ansi
IntervalCensored distribution
Parameters:
  dist       = truncated(PrimaryCensored(LogNormal(1.5, 0.75), Uniform(0.0, 1.0), AnalyticalSolver{CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}}(CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}(64, CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}([-0.9993050417357722, -0.9963401167719553, -0.9910133714767443, -0.983336253884626, -0.973326827789911, -0.9610087996520538, -0.9464113748584028, -0.9295691721319396, -0.9105221370785028, -0.8893154459951141  …  0.8893154459951141, 0.9105221370785028, 0.9295691721319396, 0.9464113748584028, 0.9610087996520538, 0.973326827789911, 0.983336253884626, 0.9910133714767443, 0.9963401167719553, 0.9993050417357722], [0.0017832807216964326, 0.004147033260562467, 0.006504457968978363, 0.008846759826363949, 0.011168139460131126, 0.013463047896718644, 0.01572603047602472, 0.01795171577569734, 0.020134823153530212, 0.02227017380838325  …  0.02227017380838325, 0.020134823153530212, 0.01795171577569734, 0.01572603047602472, 0.013463047896718644, 0.011168139460131126, 0.008846759826363949, 0.006504457968978363, 0.004147033260562467, 0.0017832807216964326])))), nothing, 10.0)
  boundaries = 1
```

Again we can sample from the distribution.

```julia
Random.seed!(123)
rand(int_censored_dist, 10)
```

```ansi
10-element Vector{Float64}:
 3.0
 1.0
 6.0
 5.0
 1.0
 7.0
 4.0
 7.0
 5.0
 6.0
```

or plot the CDFs of the different distributions.

```julia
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

![](zvodhru.png){width=600px height=450px}

Neither the primary censored nor the interval censored distributions match the true distribution due to the censoring effects and truncation at the maximum observable delay, which biases both observed distributions towards shorter delays.

## Convenience function: `double_interval_censored`

For common workflows involving the complete pipeline of primary censoring, truncation, and secondary interval censoring, the package provides a convenient `double_interval_censored` function that applies all transformations in the correct order (primary censoring → truncation → interval censoring):

```julia
# This is equivalent to the step-by-step approach above
double_censored_dist = double_interval_censored(Gamma(2, 1); upper=8, interval=2)
```

```ansi
IntervalCensored distribution
Parameters:
  dist       = truncated(PrimaryCensored(Gamma(2.0, 1.0), Uniform(0.0, 1.0), AnalyticalSolver{CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}}(CensoredDistributions.GaussLegendre{CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}}(64, CensoredDistributions._GL{Vector{Float64}, Vector{Float64}}([-0.9993050417357722, -0.9963401167719553, -0.9910133714767443, -0.983336253884626, -0.973326827789911, -0.9610087996520538, -0.9464113748584028, -0.9295691721319396, -0.9105221370785028, -0.8893154459951141  …  0.8893154459951141, 0.9105221370785028, 0.9295691721319396, 0.9464113748584028, 0.9610087996520538, 0.973326827789911, 0.983336253884626, 0.9910133714767443, 0.9963401167719553, 0.9993050417357722], [0.0017832807216964326, 0.004147033260562467, 0.006504457968978363, 0.008846759826363949, 0.011168139460131126, 0.013463047896718644, 0.01572603047602472, 0.01795171577569734, 0.020134823153530212, 0.02227017380838325  …  0.02227017380838325, 0.020134823153530212, 0.01795171577569734, 0.01572603047602472, 0.013463047896718644, 0.011168139460131126, 0.008846759826363949, 0.006504457968978363, 0.004147033260562467, 0.0017832807216964326])))), nothing, 8.0)
  boundaries = 2
```

As with all the other functions, we can sample from the distribution

```julia
Random.seed!(123)
rand(double_censored_dist, 10)
```

```ansi
10-element Vector{Float64}:
 0.0
 0.0
 2.0
 2.0
 0.0
 2.0
 2.0
 0.0
 0.0
 2.0
```

or do any of the other common distribution operations.

## Key package features

In addition to these main functions, the package also includes:
- **Distributions.jl integration:** Full compatibility with the Distributions.jl ecosystem, supporting all standard distribution methods (`pdf`, `cdf`, `quantile`, `rand`, etc.).

- **Analytical solutions:** For common combinations of primary event and delay distributions (e.g., uniform primary events with gamma, lognormal, or Weibull delays), analytical solutions provide significant computational speedups compared to numerical integration.

- **Automatic differentiation compatibility:** Full support for automatic differentiation backends including ForwardDiff.jl, ReverseDiff.jl, Mooncake.jl, and Enzyme.jl for use in probabilistic programming and optimisation.

- **Type stability:** Efficient implementation with type-stable operations for high-performance computation.

## Learning more

For the other packages CensoredDistributions works with, see [Related packages](../index.md) on the home page.

### Tutorials

For more information on the package and its integration with other packages, see the tutorials in this getting started section:
- **[Analytical CDF solutions](tutorials/analytical-primarycensored-cdfs.md)**: Understanding analytical solutions for common distribution pairs

- **[Fitting with Turing.jl](tutorials/fitting-with-turing.md)**: Bayesian inference with censored distributions

- **[Exponentially tilted primary events](tutorials/exponentially-tilted-primary-events.md)**: Understanding the impact of exponentially tilted primary events on primary event timing and the knock on impact to primary event censored distributions

### Methodological background

For methodological background on delay distributions and censoring methods, see:
- [[1](/reference/references#park2024estimating)] - Provides detailed mathematical foundations and methodological guidance for delay distribution estimation.

- [[2](/reference/references#charniga2024best)] - Offers best practices and practical advice when estimating delay distributions from real-world data.

- The [primarycensored R package documentation](https://primarycensored.epinowcast.org/dev/articles/primarycensored.html) provides additional theoretical context and examples.

## References
