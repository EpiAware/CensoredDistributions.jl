module CensoredDistributionsChainRulesCoreExt

using CensoredDistributions: _primary_cuts, _quantile_and_density,
    _sorted_unique_positions, _summed_intervals,
    _support_ends, _total_cuts
using ChainRulesCore: ChainRulesCore

# Positions are whole numbers, so they have no derivative.
ChainRulesCore.@non_differentiable _sorted_unique_positions(::Any)
ChainRulesCore.@non_differentiable _summed_intervals(::Any, ::Any)
ChainRulesCore.@non_differentiable _primary_cuts(::Any)
ChainRulesCore.@non_differentiable _total_cuts(::Any)
ChainRulesCore.@non_differentiable _support_ends(::Any)
ChainRulesCore.@non_differentiable _quantile_and_density(::Any, ::Any)

end
