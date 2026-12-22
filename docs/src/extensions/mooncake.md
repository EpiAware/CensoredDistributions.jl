# [Mooncake extension](@id extension-mooncake)

`CensoredDistributionsMooncakeExt` is loaded automatically when Mooncake is loaded alongside CensoredDistributions.

## Scope

This extension adds one AD rule for Mooncake.
It gives `_sorted_unique_positions`, which finds the order of the interval boundaries for a vector of values, a zero derivative.
Positions are whole numbers, so they carry no gradient.
The boundaries themselves do when they are fitted.
The rules for the gamma CDF that CensoredDistributions uses come from EpiAwareADTools.
