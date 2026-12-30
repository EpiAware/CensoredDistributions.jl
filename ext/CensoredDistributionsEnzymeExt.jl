module CensoredDistributionsEnzymeExt

using CensoredDistributions: _on_tape, _primary_cuts, _quantile_and_density,
    _sorted_unique_positions, _summed_intervals,
    _support_ends, _total_cuts
using Enzyme.EnzymeRules: EnzymeRules

# Positions are whole numbers, so they have no derivative. Enzyme's strict type
# analysis rejects the sort that finds them.
EnzymeRules.inactive(::typeof(_sorted_unique_positions), args...) = nothing
EnzymeRules.inactive(::typeof(_summed_intervals), args...) = nothing
EnzymeRules.inactive(::typeof(_primary_cuts), args...) = nothing
EnzymeRules.inactive(::typeof(_total_cuts), args...) = nothing
EnzymeRules.inactive(::typeof(_support_ends), args...) = nothing
EnzymeRules.inactive(::typeof(_quantile_and_density), args...) = nothing

# A question about types. For a mixture of different families it is answered by
# looking at each component, which Enzyme would otherwise differentiate.
EnzymeRules.inactive(::typeof(_on_tape), args...) = nothing

end
