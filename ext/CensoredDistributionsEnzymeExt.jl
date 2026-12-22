module CensoredDistributionsEnzymeExt

using CensoredDistributions: _sorted_unique_positions
using Enzyme.EnzymeRules: EnzymeRules

# Positions are whole numbers, so they have no derivative. Enzyme's strict type
# analysis rejects the sort that finds them.
EnzymeRules.inactive(::typeof(_sorted_unique_positions), args...) = nothing

end
