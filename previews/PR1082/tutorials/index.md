# Getting started

A delay distribution describes the time between two events, such as infection and symptom onset. Observed delays are rarely exact, for three reasons:
- **Primary event censoring**: the first event is only known to lie in an interval, often a day.

- **Secondary event censoring**: the second event is also only known to lie in an interval.

- **Truncation**: delays longer than the time since the first event are not yet observed.

When both events are censored we call this double interval censoring. Ignoring these effects biases estimates of the delay distribution. `CensoredDistributions` builds distributions that include them, so a model can be fitted to the data as observed.

## Set up

Each page names the packages it loads. The docs environment of the repository has them all, at versions that work together:

```sh
git clone https://github.com/EpiAware/CensoredDistributions.jl
cd CensoredDistributions.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs
```

This page also loads Distributions, and CairoMakie, AlgebraOfGraphics and DataFramesMeta for its tables and plots.

## A delay as it is recorded

Here a delay is recorded in whole days, and cases are only followed for ten days. [`double_interval_censored`](/lib/public#CensoredDistributions.double_interval_censored) puts the day of the first event, the day of the second event and the end of follow-up into the delay.

```julia
using CensoredDistributions, Distributions, Random
using CairoMakie, AlgebraOfGraphics, DataFramesMeta

delay = LogNormal(1.5, 0.75)
recorded = double_interval_censored(delay, Uniform(0, 1); upper = 10, interval = 1)
```

The bars are the chance of each recorded delay, and the line is the delay itself. Recorded delays are shorter, because long ones have not been seen yet.

```julia
days = 0:9
ts = 0:0.05:15
draw(
    data((; days, chance = pdf(recorded, days))) *
    mapping(:days, :chance) * visual(BarPlot, color = (:steelblue, 0.5)) +
    data((; ts, density = pdf.(delay, ts))) *
    mapping(:ts, :density) * visual(Lines, linewidth = 2);
    axis = (xlabel = "Delay (days)", ylabel = "Probability or density")
)
```

![](zmmofgs.png){width=600px height=450px}

It is a distribution like any other, so it simulates and scores data. Score many delays in one call, as here, which is faster than one at a time.

```julia
rand(Xoshiro(1), recorded, 5)
```

```ansi
5-element Vector{Float64}:
 6.0
 6.0
 3.0
 4.0
 4.0
```

```julia
logpdf(recorded, [3.0, 5.0, 2.0])
```

```ansi
3-element Vector{Float64}:
 -1.7141379464468873
 -2.0759881940088545
 -1.7730625865692338
```

## Daily probabilities that sum to one

Models that convolve a delay with a time series need its probability on each day. With `upper` set, these already sum to one, so there is no need to normalise them.

```julia
sum(pdf(recorded, 0:9))
```

```ansi
1.0
```

Add `lower` to leave out the first days as well. For example, `lower = 1` gives a generation interval with no chance of day zero.

```julia
from_day_one = double_interval_censored(
    delay, Uniform(0, 1); lower = 1, upper = 10, interval = 1
)
pdf(from_day_one, 0), sum(pdf(from_day_one, 1:9))
```

```ansi
(0.0, 1.0000000000000007)
```

## One step at a time

`double_interval_censored` does three things in order, and each has a function of its own.

|                                          Step |                                                                   Function |
| ---------------------------------------------:| --------------------------------------------------------------------------:|
|    The first event is somewhere in its window |   [`primary_censored`](/lib/public#CensoredDistributions.primary_censored) |
| Delays longer than the follow-up are not seen |                                         `truncated`, from Distributions.jl |
|    The second event is recorded by its window | [`interval_censored`](/lib/public#CensoredDistributions.interval_censored) |

```julia
window = primary_censored(delay, Uniform(0, 1))
followed = truncated(window; upper = 10)
by_day = interval_censored(followed, 1)

steps = ["the delay" => delay, "1. first event in a window" => window,
    "2. ten days of follow-up" => followed, "3. recorded by day" => by_day]
curves = reduce(vcat,
    DataFrame(t = ts, p = cdf.(d, ts), step = name) for (name, d) in steps)
draw(
    data(curves) *
    mapping(:t, :p, color = :step => presorted => "") *
    visual(Lines, linewidth = 2);
    axis = (xlabel = "Delay (days)", ylabel = "Cumulative probability")
)
```

![](fjofaxe.png){width=600px height=450px}

With a primary event window from 0 to 1, the cdf of the first step averages the delay over the window:

$$F_{\text{cens}}(q) = \int_{0}^{1} F(q - p) \cdot f_{\text{primary}}(p) \, dp$$

where $F$ is the cdf of the delay and $f_{\text{primary}}$ is the density of the primary event time. The [primarycensored](https://primarycensored.epinowcast.org/dev/articles/primarycensored.html) documentation gives the theory.

## Marginal and latent event-time forms

By default a censored delay is _marginal_, with each within-window primary event time integrated out inside the likelihood, leaving only the delay parameters to infer. The package also provides a _latent_ form that instead treats the primary event times as model variables, drawn from [`PrimaryEvent`](/lib/public#CensoredDistributions.PrimaryEvent), the distribution of the primary event times, with the observed delays following [`PrimaryConditional`](/lib/public#CensoredDistributions.PrimaryConditional), their distribution given those primaries. Both forms describe the same model. Prefer the marginal form for speed, and reach for the latent form when you want the per-record primary event times in the posterior.

Convert any censored delay to its latent form with [`latent`](/lib/public#CensoredDistributions.latent). A draw pairs the sampled primary event time with the observed delay it implies, as a labelled record:

```julia
rand(Xoshiro(1), latent(recorded))
```

```ansi
(primary = 0.07336635446929285, observed = 6.0)
```

[`marginal`](/lib/public#CensoredDistributions.marginal) inverts this to recover the marginal distribution. See [the latent section](/tutorials/fitting-with-turing#Fitting-the-same-model-in-latent-form) of the Fitting with Turing.jl tutorial.

## Learning more

For the other packages CensoredDistributions works with, see [Related packages](../index.md) on the home page.

### Tutorials

For more information on the package and its integration with other packages, see the tutorials in this getting started section:
- **[Analytical CDF solutions](analytical-primarycensored-cdfs.md)**: Which delays have a formula, and the time it saves

- **[Fitting with Turing.jl](fitting-with-turing.md)**: Fitting a delay, and what goes wrong without the correction

- **[Covariates and groups](covariates-and-groups.md)**: Fitting a line list in which the delay depends on age and hospital

- **[Exponentially tilted primary events](exponentially-tilted-primary-events.md)**: What a growing or shrinking epidemic does to recorded delays

### Methodological background

For methodological background on delay distributions and censoring methods, see:
- [[1](/reference/references#park2024estimating)] - Provides detailed mathematical foundations and methodological guidance for delay distribution estimation.

- [[2](/reference/references#charniga2024best)] - Offers best practices and practical advice when estimating delay distributions from real-world data.

- The [primarycensored R package documentation](https://primarycensored.epinowcast.org/dev/articles/primarycensored.html) provides additional theoretical context and examples.

## References
