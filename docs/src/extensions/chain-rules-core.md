# [ChainRulesCore extension](@id extension-chain-rules-core)

`CensoredDistributionsChainRulesCoreExt` is loaded automatically when ChainRulesCore is loaded alongside CensoredDistributions.

## Scope

This extension adds one AD rule for ChainRulesCore-based backends such as ReverseDiff.
It marks `_sorted_unique_positions`, which finds the order of the interval boundaries for a vector of values, as non-differentiable.
Positions are whole numbers, so they carry no gradient.
The boundaries themselves do when they are fitted.
The rules for the gamma CDF that CensoredDistributions uses come from EpiAwareADTools.
