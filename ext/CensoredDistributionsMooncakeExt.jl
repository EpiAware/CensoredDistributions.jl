module CensoredDistributionsMooncakeExt

using CensoredDistributions: _sorted_unique_positions
using Mooncake: Mooncake

# Positions are whole numbers, so they have no derivative. Mooncake refuses the
# bitcasts inside the sort that finds them.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_sorted_unique_positions), AbstractVector,
}

end
