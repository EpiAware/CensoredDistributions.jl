module CensoredDistributionsEnzymeExt

using CensoredDistributions: _on_tape, _sorted_unique_positions
using Enzyme.EnzymeRules: EnzymeRules

# Positions are whole numbers, so they have no derivative. Enzyme's strict type
# analysis rejects the sort that finds them.
EnzymeRules.inactive(::typeof(_sorted_unique_positions), args...) = nothing

# A question about types. For a mixture of different families it is answered by
# looking at each component, which Enzyme would otherwise differentiate.
EnzymeRules.inactive(::typeof(_on_tape), args...) = nothing

end
