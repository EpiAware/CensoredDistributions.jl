# A mass far in a tail is too small for a number while its log is not. The
# expected values are exact, from `erfc` in 400 bit arithmetic, or 4000 bits for
# the truncated law, with derivatives from central differences.
@testitem "A daily mass too small for a number still has a score" tags = [
    :ad, :forwarddiff,
] begin
    using CensoredDistributions, Distributions
    using ForwardDiff: gradient

    law(θ; kwargs...) = double_interval_censored(
        Normal(θ[1], θ[2]), Uniform(0, 1); kwargs...
    )
    far(θ) = logpdf(law(θ; interval = 1), 1000)
    @test far([3.0, 1.0]) ≈ -496022.7264360725
    @test gradient(far, [3.0, 1.0]) ≈ [996.0020080260559, 992018.9999939518]

    kept(θ) = logpdf(Normal(θ[1], θ[2]), 999) +
        sum(logpdf(law(θ; upper = 10, interval = 1), [6, 7])) +
        logpdf(law(θ; upper = 10), 7)
    @test kept([1000.0, 1.0]) ≈ -7925.534345003586
    @test gradient(kept, [1000.0, 1.0]) ≈
        [-8.998976675242139, 15860.000004155087]
end
