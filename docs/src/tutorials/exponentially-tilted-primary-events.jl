md"""
# How exponentially tilted primary events affect observed delay distributions

When an epidemic grows, more people are infected at the end of a week than at the start.
If you only know the week of infection, that changes what the recorded delays look like.
`ExponentiallyTilted`, from [ConvolvedDistributions](https://convolveddistributions.epiaware.org/dev/), describes when infections happen inside such a window.
[Set up](@ref setup) shows how to get the packages this page loads.
"""

using CensoredDistributions
using ConvolvedDistributions: ExponentiallyTilted
using Distributions
using CairoMakie, AlgebraOfGraphics

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)
md"""
## When infections happen

Here the week of infection is known, and the epidemic grows or shrinks by 10% a day.
"""

window = 7.0
phases = [
    "shrinking" => ExponentiallyTilted(0.0, window, -0.1),
    "flat" => Uniform(0.0, window),
    "growing" => ExponentiallyTilted(0.0, window, 0.1),
]

function compare(f, dists, xs; xlabel, ylabel)
    curves = (
        x = repeat(xs, length(dists)),
        y = reduce(vcat, [f.(last(d), xs) for d in dists]),
        phase = repeat(first.(dists); inner = length(xs)),
    )
    return draw(
        data(curves) *
            mapping(
            :x => xlabel, :y => ylabel, color = :phase => presorted => "Epidemic"
        ) *
            visual(Lines, linewidth = 2);
        figure = (size = (600, 350),)
    )
end

compare(
    pdf, phases, collect(range(0.0, window; length = 100));
    xlabel = "Day of the week of infection", ylabel = "Density"
)

md"""
## What it does to recorded delays

A recorded delay counts from the start of the window.
In a growing epidemic people are infected later in the week, so their recorded delays are longer.
"""

incubation = Gamma(4.0, 1.5)
recorded = [
    phase => primary_censored(incubation, infection)
        for (phase, infection) in phases
]

compare(
    pdf, recorded, collect(range(0.0, 25.0; length = 200));
    xlabel = "Recorded delay (days)", ylabel = "Density"
)

md"""
Fitting these data as if the epidemic were flat would make the incubation period look too long when it grows, and too short when it shrinks.

## When it matters

The figure shows how far the average recorded delay moves from that of a flat epidemic.
With infections known to the day it hardly moves.
With infections known to the week it moves by almost half a day at 10% growth.
"""

rates = [-0.2:0.01:-0.01; 0.01:0.01:0.2]
shift(r, w) = mean(ExponentiallyTilted(0.0, w, r)) - w / 2
shifts = (
    rate = repeat(100 .* rates, 2),
    shift = [shift.(rates, 1.0); shift.(rates, 7.0)],
    window = repeat(["day", "week"]; inner = length(rates)),
)
draw(
    data(shifts) *
        mapping(
        :rate => "Growth (% a day)", :shift => "Change in average delay (days)",
        color = :window => "Infection known to the"
    ) *
        visual(Lines, linewidth = 2);
    figure = (size = (600, 350),)
)

md"""
Use `ExponentiallyTilted` when windows are wide and you know the growth rate.
A `Uniform` window is faster and is close enough for daily data.

It works in [`double_interval_censored`](@ref) too, for events that are both known only to a window.
"""

double_interval_censored(
    incubation, ExponentiallyTilted(0.0, window, 0.1); interval = window
)

md"""
## References

- [park2024estimating](@cite): estimating delays during an epidemic.
- [charniga2024best](@cite): best practices for delay distributions.
- [SISMID tutorial](https://nfidd.github.io/sismid/sessions/biases-in-delay-distributions.html): interactive examples of these biases.
"""
