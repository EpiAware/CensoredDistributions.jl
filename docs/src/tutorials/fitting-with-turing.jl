md"""
# Fitting CensoredDistributions.jl modified distributions with Turing.jl

Delays recorded in days, and cut short by the date of the analysis, give biased estimates if they are fitted as they stand.
This tutorial fits a delay with those problems built into the model, and shows what goes wrong without them.
[Set up](@ref setup) shows how to get the packages this page loads.
"""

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
md"""
## The data

Each of 2,000 people has an infection known to a window of one to three days, a symptom onset known to a window of one to three days, and 8 to 12 days of follow-up.
[`double_interval_censored`](@ref) puts all three into the delay.
"""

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

# People with the same record are counted once and given a weight, which makes the fit faster.

records = @combine(groupby(people, All()), :people = length(:delay))
first(records, 5)

md"""
## The model

Each record has its own windows and follow-up, so each has its own distribution.
"""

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

md"""
## What it corrects

This model takes the same delays at face value.
"""

@model function uncorrected_model(delays, people)
    mu ~ Normal(1.0, 2.0)
    sigma ~ truncated(Normal(0.5, 1.0); lower = 0.0)
    delays ~ product_distribution(weight.(LogNormal(mu, sigma), people))
end

uncorrected = sample(
    Xoshiro(1),
    ## A recorded delay of zero is impossible for a LogNormal.
    uncorrected_model(max.(records.delay, 0.5), records.people),
    NUTS(; adtype = AutoMooncakeForward()), 500;
    chain_type = VNChain, progress = false
);

# The bands hold 90% of the fitted densities, and the dashed line is the true delay.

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

md"""
## Fitting the same model in latent form

The model above averages over when in its window each infection happened.
The latent form estimates each infection time as well.
Use it when you want those times, because it is slower.
Only the last two lines of the model change.
Everyone fitted here has the same three-day infection window, so [`PrimaryEvent`](@ref) takes one distribution and the number of people.
This is much faster than a vector of distributions.
If the windows had different widths, `u ~ filldist(Uniform(0, 1), length(dists))` would give each infection's position in its window, and `u .* records.pwindow` its time.
"""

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

# Someone with a short recorded delay was probably infected early in the window, because the delay counts from its start.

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

md"""
## Where next

- [Automatic differentiation backends](@ref ad-backends) compares the backends for these models.
- [Covariates and groups](covariates-and-groups.md) lets the delay differ between people.
- [Exponentially tilted primary events](exponentially-tilted-primary-events.md) covers infections that are not spread evenly over a window.
"""
