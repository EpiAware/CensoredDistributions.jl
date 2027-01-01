# Fitting a delay that varies between people

The time from symptom onset to hospital admission can depend on a person's age and on the hospital. Both dates are recorded to the day, and only people admitted by the date of the analysis are in the data. This tutorial fits all of that at once with [Wren](https://juliabayes.org/Wren.jl/). The model is the one the R package [epidist](https://epidist.epinowcast.org) uses. [Set up](/tutorials/index#setup) shows how to get the packages this page loads.

```julia
using CensoredDistributions
using Distributions
using Wren
import Enzyme
using DataFramesMeta, Dates, Random, Statistics
using CairoMakie, AlgebraOfGraphics

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)
```

## The data

The line list is simulated, so the answer is known. The mean of the log delay rises with age and differs between five hospitals. [`double_interval_censored`](/lib/public#CensoredDistributions.double_interval_censored) turns each person's delay into one recorded in whole days.

```julia
cutoff = Date(2026, 3, 31)
effects = [-0.35, -0.1, 0.0, 0.15, 0.4]
law(age, effect) = LogNormal(1.6 + 0.15 * (age - 50) / 10 + effect, 0.6)

rng = Xoshiro(2)
days_ago = floor.(Int, rand(rng, truncated(Exponential(12); upper = 45), 1_000))
people = DataFrame(
    onset = cutoff .- Day.(days_ago), age = rand(rng, 20:80, 1_000),
    hospital = rand(rng, 1:5, 1_000)
)
people.admission = map(eachrow(people)) do p
    recorded = double_interval_censored(
        law(p.age, effects[p.hospital]), Uniform(0, 1); interval = 1
    )
    p.onset + Day(rand(rng, recorded))
end;
```

Anyone admitted after the cut-off is missing, which is a third of them.

```julia
admitted = @subset(people, :admission .<= cutoff)
first(admitted, 5)
```

5×4 DataFrameRowonsetagehospitaladmissionDateInt64Int64Date12026-03-064432026-03-1022026-02-276642026-03-0732026-03-246122026-03-2942026-03-132252026-03-3052026-03-125142026-03-20

Two numbers for each person come from the dates: the recorded delay, and the days from the start of the onset date to the end of the cut-off date. Nobody with a delay longer than the second number can be in the data.

```julia
@transform!(
    admitted, :delay = Dates.value.(:admission .- :onset),
    :followup = Dates.value.(cutoff .- :onset) .+ 1
);
```

## The model

Each person has their own `LogNormal`, and [`double_interval_censored`](/lib/public#CensoredDistributions.double_interval_censored) adds the recording by day and the cut-off. The hospital effects share a spread `τ`, so a hospital with few people is pulled towards the others.

```julia
@wren function admission_model(delay, followup, age, hospital)
    a ~ Normal(1.5, 1.0)
    b ~ Normal(0.0, 0.5)
    σ ~ truncated(Normal(0.5, 0.5); lower = 0.0)
    τ ~ truncated(Normal(0.0, 0.5); lower = 0.0)
    @iid u ~ Normal() size = 5
    for i in eachindex(delay)
        μ = a + b * age[i] + τ * u[hospital[i]]
        @observe delay[i] ~ double_interval_censored(
            LogNormal(μ, σ), Uniform(0, 1); upper = followup[i], interval = 1
        )
    end
end

fit = nuts(
    Xoshiro(1),
    admission_model(
        admitted.delay, admitted.followup, (admitted.age .- 50) ./ 10,
        admitted.hospital
    ),
    1000; progress = false
)
summarystats(fit)
```

```
╭─FlexiSummary (9 statistics) ─────────────────────────────────────────────────╮
│   iter    collapsed                                                          │
│   chain   collapsed                                                          │
│ ↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95]          │
│                                                                              │
│ Parameters (9) ── VarNames.VarName                                           │
│  Float64  a, b, σ, τ, u[1], u[2], u[3], u[4], u[5]                           │
│                                                                              │
│ Extras (9)                                                                   │
│  Float64  step_size, tree_depth, is_divergent, is_max_depth, acceptance_rate │
│           log_density, logprior, loglikelihood, logjoint                     │
│                                                                              │
│ Summary                                                                      │
│  param  mean     std     mcse    …  rhat    q5       q50      q95            │
│  a      1.6169   0.1749  0.0105     1.0140  1.3441   1.6195   1.8988         │
│  b      0.1761   0.0178  0.0006     1.0015  0.1467   0.1751   0.2071         │
│  σ      0.6149   0.0233  0.0010     0.9994  0.5782   0.6139   0.6538         │
│  τ      0.4026   0.1466  0.0076     1.0131  0.2249   0.3763   0.6689         │
│  u[1]   -1.3232  0.6401  0.0347  …  1.0038  -2.4417  -1.2673  -0.3663        │
│  u[2]   -0.3641  0.4836  0.0262     1.0052  -1.1608  -0.3364  0.4370         │
│  u[3]   0.3058   0.4490  0.0247     1.0036  -0.4197  0.3051   1.0735         │
│  u[4]   0.6256   0.4803  0.0260     1.0064  -0.1195  0.5983   1.4329         │
│  u[5]   0.9815   0.5173  0.0272     1.0086  0.1886   0.9642   1.8472         │
╰──────────────────────────────────────────────────────────────────────────────╯
```

## The fit

The mean delay of a 50-year-old at each hospital, with 90% intervals, beside the truth. The mean of the recorded delays is lower at every hospital, because people with long delays had not been admitted yet.

```julia
draws(name) = vec(fit[name])
delays = [
    mean.(
        LogNormal.(a + t * u[h], s) for (a, t, u, s) in
            zip(draws(:a), draws(:τ), draws(:u), draws(:σ))
    )
        for h in 1:5
]
fitted = (
    hospital = 1:5, mean = mean.(delays),
    lower = quantile.(delays, 0.05), upper = quantile.(delays, 0.95),
)
points = vcat(
    DataFrame(hospital = 1:5, mean = mean.(delays), source = "fit"),
    DataFrame(
        hospital = 1:5, mean = mean.(law.(50, effects)), source = "truth"
    ),
    @combine(
        groupby(admitted, :hospital), :mean = mean(:delay),
        :source = "mean of the recorded delays"
    )
)
draw(
    data(fitted) * mapping(:hospital, :lower, :upper) *
        visual(Rangebars, color = :grey) +
        data(points) *
        mapping(:hospital, :mean, color = :source => "", marker = :source => "") *
        visual(Scatter, markersize = 12);
    figure = (size = (600, 350),),
    axis = (xlabel = "Hospital", ylabel = "Mean delay (days)")
)
```

## Many people with the same record

If several people share the same dates, age and hospital, score the record once with [`weight`](https://modifieddistributions.epiaware.org/dev/) from ModifiedDistributions. It helps with few groups and short delays, and hardly at all here, where almost every record is different.
