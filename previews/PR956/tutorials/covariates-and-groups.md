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
│  a      1.6312   0.1737  0.0102     1.0122  1.3542   1.6289   1.9141         │
│  b      0.1754   0.0169  0.0006     1.0058  0.1492   0.1752   0.2037         │
│  σ      0.6152   0.0239  0.0009     1.0007  0.5777   0.6140   0.6560         │
│  τ      0.3939   0.1518  0.0090     0.9993  0.2106   0.3631   0.6834         │
│  u[1]   -1.3807  0.6427  0.0373  …  1.0046  -2.5269  -1.3463  -0.3770        │
│  u[2]   -0.3972  0.4889  0.0263     1.0060  -1.2514  -0.3764  0.3728         │
│  u[3]   0.3075   0.4620  0.0296     1.0078  -0.4482  0.3033   1.0618         │
│  u[4]   0.6349   0.5038  0.0340     1.0096  -0.1680  0.6293   1.4796         │
│  u[5]   0.9878   0.5616  0.0404     1.0074  0.1069   0.9816   1.9450         │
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
