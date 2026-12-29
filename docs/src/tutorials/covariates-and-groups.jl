md"""
# [Fitting a delay that varies between people](@id covariates-and-groups)

The time from symptom onset to hospital admission can depend on a person's age and on the hospital.
Both dates are recorded to the day, and only people admitted by the date of the analysis are in the data.
This tutorial fits all of that at once with [Wren](https://juliabayes.org/Wren.jl/).
The model is the one the R package [epidist](https://epidist.epinowcast.org) uses.
[Set up](@ref setup) shows how to get the packages this page loads.
"""

using CensoredDistributions
using Distributions
using Wren
import Enzyme
using DataFramesMeta, Dates, Random, Statistics
using CairoMakie, AlgebraOfGraphics

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)

md"""
## The data

The line list is simulated, so the answer is known.
The mean of the log delay rises with age and differs between five hospitals.
[`double_interval_censored`](@ref) turns each person's delay into one recorded in whole days.
"""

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

# Anyone admitted after the cut-off is missing, which is a third of them.

admitted = @subset(people, :admission .<= cutoff)
first(admitted, 5)

md"""
Two numbers for each person come from the dates: the recorded delay, and the days from the start of the onset date to the end of the cut-off date.
Nobody with a delay longer than the second number can be in the data.
"""

@transform!(
    admitted, :delay = Dates.value.(:admission .- :onset),
    :followup = Dates.value.(cutoff .- :onset) .+ 1
);

md"""
## The model

Each person has their own `LogNormal`, and [`double_interval_censored`](@ref) adds the recording by day and the cut-off.
The hospital effects share a spread `τ`, so a hospital with few people is pulled towards the others.
"""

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

md"""
## The fit

The mean delay of a 50-year-old at each hospital, with 90% intervals, beside the truth.
The mean of the recorded delays is lower at every hospital, because people with long delays had not been admitted yet.
"""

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

md"""
## Many people with the same record

If several people share the same dates, age and hospital, score the record once with [`weight`](https://modifieddistributions.epiaware.org/dev/) from ModifiedDistributions.
It helps with few groups and short delays, and hardly at all here, where almost every record is different.
"""
