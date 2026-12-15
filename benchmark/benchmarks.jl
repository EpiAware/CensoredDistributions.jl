using BenchmarkTools
using CensoredDistributions
using Distributions

const SUITE = BenchmarkGroup()

# Test data for evaluation
const TEST_X = 2.5
const TEST_P = 0.5
# Vector for batch operations
const TEST_XS = collect(range(0.1, 10.0, length = 100))

# The evaluation benchmarks every distribution group shares.
function _dist_benchmarks!(group, d)
    group["cdf"] = @benchmarkable cdf.($d, $TEST_XS)
    group["pdf"] = @benchmarkable pdf.($d, $TEST_XS)
    group["logpdf"] = @benchmarkable logpdf.($d, $TEST_XS)
    group["rand"] = @benchmarkable rand($d, 100)
    return group
end

# Include benchmark definitions
include("src/primarycensored.jl")
include("src/intervalcensored.jl")
include("src/doubleintervalcensored.jl")
include("src/ad_gradients.jl")
