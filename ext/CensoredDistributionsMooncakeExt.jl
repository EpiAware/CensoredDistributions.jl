module CensoredDistributionsMooncakeExt

using CensoredDistributions: _primary_cuts, _quantile_and_density,
    _sorted_unique_positions, _summed_intervals,
    _support_ends, _total_cuts
using Mooncake: Mooncake

# Positions are whole numbers, so they have no derivative. Mooncake refuses the
# bitcasts inside the sort that finds them.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_sorted_unique_positions), AbstractVector,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_summed_intervals), Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_primary_cuts), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_total_cuts), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_support_ends), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_quantile_and_density), Any, Any,
}

end
