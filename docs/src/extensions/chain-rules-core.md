# [ChainRulesCore extension](@id extension-chain-rules-core)

`CensoredDistributionsChainRulesCoreExt` is loaded automatically when ChainRulesCore is loaded alongside CensoredDistributions.

## Scope

This extension adds one AD rule for ChainRulesCore-based backends such as ReverseDiff.
It marks `_collect_unique_boundaries`, which finds the interval boundaries for a batched `IntervalCensored` density, as non-differentiable.
The boundaries depend only on the observed data, not on the distribution parameters, so they carry no gradient.
The gradient flows through the CDF evaluations at those boundaries.
The rules for the gamma CDF that CensoredDistributions uses come from EpiAwareADTools.
