# Fitting CensoredDistributions.jl modified distributions with Turing.jl

Delays recorded in days, and cut short by the date of the analysis, give biased estimates if they are fitted as they stand. This tutorial fits a delay with those problems built into the model, and shows what goes wrong without them. [Set up](/tutorials/index#setup) shows how to get the packages this page loads.

```julia
using CensoredDistributions
using ModifiedDistributions: weight
using Distributions
using Turing, FlexiChains
using ADTypes: AutoMooncake, AutoMooncakeForward
import Mooncake
using DataFramesMeta
using Random, StatsBase
using CairoMakie, AlgebraOfGraphics

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)
```

## The data

Each of 2,000 people has an infection known to a window of one to three days, a symptom onset known to a window of one to three days, and 8 to 12 days of follow-up. [`double_interval_censored`](/lib/public#CensoredDistributions.double_interval_censored) puts all three into the delay.

```julia
truth = LogNormal(1.5, 0.75)

function recorded_delay(delay, pwindow, swindow, followup)
    return double_interval_censored(
        delay, Uniform(0, pwindow); upper = followup, interval = swindow
    )
end

rng = Xoshiro(123)
people = DataFrame(
    pwindow = rand(rng, 1:3, 2000), swindow = rand(rng, 1:3, 2000),
    followup = rand(rng, 8:12, 2000)
)
people.delay = [
    rand(rng, recorded_delay(truth, p.pwindow, p.swindow, p.followup))
        for p in eachrow(people)
];
```

People with the same record are counted once and given a weight, which makes the fit faster.

```julia
records = @combine(groupby(people, All()), :people = length(:delay))
first(records, 5)
```

5×5 DataFrameRowpwindowswindowfollowupdelaypeopleInt64Int64Int64Float64Int6411180.0121182.0631183.0841184.0551185.08

## The model

Each record has its own windows and follow-up, so each has its own distribution.

```julia
@model function delay_model(delays, records)
    mu ~ Normal(1.0, 2.0)
    sigma ~ truncated(Normal(0.5, 1.0); lower = 0.0)
    dists = recorded_delay.(
        LogNormal(mu, sigma), records.pwindow, records.swindow, records.followup
    )
    delays ~ product_distribution(weight.(dists, records.people))
end

fit = sample(
    Xoshiro(1), delay_model(records.delay, records),
    NUTS(; adtype = AutoMooncakeForward()), 500;
    chain_type = VNChain, progress = false
)
summarystats(fit)
```

```
╭─FlexiSummary (9 statistics) ─────────────────────────────────────────────────╮
│   iter    collapsed                                                          │
│   chain   collapsed                                                          │
│ ↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95]          │
│                                                                              │
│ Parameters (2) ── AbstractPPL.VarName                                        │
│  Float64  mu, sigma                                                          │
│                                                                              │
│ Extras (14)                                                                  │
│  Float64  n_steps, is_accept, acceptance_rate, log_density                   │
│           hamiltonian_energy, hamiltonian_energy_error                       │
│           max_hamiltonian_energy_error, tree_depth, numerical_error          │
│           step_size, nom_step_size, logprior, loglikelihood, logjoint        │
│                                                                              │
│ Summary                                                                      │
│  param  mean    std     mcse    …  rhat    q5      q50     q95               │
│  mu     1.4693  0.0352  0.0027     1.0022  1.4130  1.4692  1.5269            │
│  sigma  0.7593  0.0299  0.0025     1.0000  0.7114  0.7579  0.8118            │
╰──────────────────────────────────────────────────────────────────────────────╯
```

## What it corrects

This model takes the same delays at face value.

```julia
@model function uncorrected_model(delays, people)
    mu ~ Normal(1.0, 2.0)
    sigma ~ truncated(Normal(0.5, 1.0); lower = 0.0)
    delays ~ product_distribution(weight.(LogNormal(mu, sigma), people))
end

uncorrected = sample(
    Xoshiro(1),
    # A recorded delay of zero is impossible for a LogNormal.
    uncorrected_model(max.(records.delay, 0.5), records.people),
    NUTS(; adtype = AutoMooncakeForward()), 500;
    chain_type = VNChain, progress = false
);
```

```
┌ Info: Found initial step size
└   ϵ = 0.00625

```

The bands hold 90% of the fitted densities, and the dashed line is the true delay.

```julia
ts = collect(range(0.05, 20.0; length = 200))
function band(chain, label)
    mus, sigmas = vec(chain[@varname(mu)]), vec(chain[@varname(sigma)])
    at = [pdf(LogNormal(m, s), t) for t in ts, (m, s) in zip(mus, sigmas)]
    return (
        t = ts, lower = [quantile(row, 0.05) for row in eachrow(at)],
        upper = [quantile(row, 0.95) for row in eachrow(at)],
        model = fill(label, length(ts)),
    )
end
draw(
    (data(band(fit, "corrected")) + data(band(uncorrected, "face value"))) *
        mapping(:t, :lower, :upper, color = :model => "") *
        visual(Band, alpha = 0.5) +
        data((t = ts, density = pdf.(truth, ts))) *
        mapping(:t, :density) * visual(Lines, linestyle = :dash);
    figure = (size = (600, 350),),
    axis = (xlabel = "Delay (days)", ylabel = "Density")
)
```

## Fitting the same model in latent form

The model above averages over when in its window each infection happened. The latent form estimates each infection time as well. Use it when you want those times, because it is slower. Only the last two lines of the model change. Everyone fitted here has the same three-day infection window, so [`PrimaryEvent`](/lib/public#CensoredDistributions.PrimaryEvent) takes one distribution and the number of people. This is much faster than a vector of distributions. If the windows had different widths, `u ~ filldist(Uniform(0, 1), length(dists))` would give each infection's position in its window, and `u .* records.pwindow` its time.

```julia
@model function latent_model(delays, records)
    mu ~ Normal(1.0, 2.0)
    sigma ~ truncated(Normal(0.5, 1.0); lower = 0.0)
    dists = recorded_delay.(
        LogNormal(mu, sigma), records.pwindow, records.swindow, records.followup
    )
    infected ~ PrimaryEvent(first(dists), length(dists))
    delays ~ PrimaryConditional(dists, infected)
end

some = first(people[people.pwindow .== 3, :], 100)
latent_fit = sample(
    Xoshiro(1), latent_model(some.delay, some),
    NUTS(0.9; adtype = AutoMooncake(; config = nothing)), 500;
    chain_type = VNChain, progress = false
);
```

```
┌ Info: Found initial step size
└   ϵ = 0.05

```

Someone with a short recorded delay was probably infected early in the window, because the delay counts from its start.

```julia
infected = reduce(hcat, vec(latent_fit[@varname(infected)]))
estimates = (
    delay = some.delay, infected = vec(mean(infected; dims = 2)),
)
draw(
    data(estimates) *
        mapping(
        :delay => "Recorded delay (days)",
        :infected => "Estimated infection time in the window (days)"
    ) *
        visual(Scatter, color = (:steelblue, 0.5));
    figure = (size = (600, 350),)
)
```

## Where next
- [Automatic differentiation backends](/benchmarks/ad-comparison#ad-backends) compares the backends for these models.

- [Covariates and groups](covariates-and-groups.md) lets the delay differ between people.

- [Exponentially tilted primary events](exponentially-tilted-primary-events.md) covers infections that are not spread evenly over a window.
