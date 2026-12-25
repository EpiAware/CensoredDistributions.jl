# [ChainRulesCore extension](@id extension-chain-rules-core)

`CensoredDistributionsChainRulesCoreExt` is loaded automatically when ChainRulesCore is loaded alongside CensoredDistributions.

## Scope

This extension marks these functions as non-differentiable for ChainRulesCore-based backends such as ReverseDiff.

- `_sorted_unique_positions` finds the order of the interval boundaries for a vector of values.
- `_summed_intervals` picks the intervals that a mean or variance sums over.
- `_primary_cuts` and `_total_cuts` split the range of an integral for the moments of a latent delay.
- `_quantile_and_density` searches for a quantile.

Orders, ranges and splits do not depend on the parameters in a way that has a gradient.
A quantile does, and its gradient is added after the search, from the CDF and the density there.
Interval boundaries carry a gradient when they are fitted.

The rules for the gamma CDF that CensoredDistributions uses come from EpiAwareADTools.
