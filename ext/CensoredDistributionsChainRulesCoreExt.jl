module CensoredDistributionsChainRulesCoreExt

using CensoredDistributions: _sorted_unique_positions
using ChainRulesCore: ChainRulesCore

# Positions are whole numbers, so they have no derivative.
ChainRulesCore.@non_differentiable _sorted_unique_positions(::Any)

end
