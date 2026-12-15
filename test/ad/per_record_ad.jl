@testitem "Strict Enzyme on per-record bounds (issue #972)" tags = [
    :ad, :enzyme, :enzyme_reverse, :enzyme_forward,
] begin
    # Pins the per-record product logpdf: with a vector `upper`, scoring the
    # whole product law must differentiate under plain Enzyme (no runtime
    # activity) in both modes and match ForwardDiff.
    using ADTypes: AutoEnzyme, AutoForwardDiff
    using CensoredDistributions: double_interval_censored
    using Distributions: Gamma, Uniform, logpdf
    using DifferentiationInterface: gradient, Constant
    using Enzyme: Enzyme
    using ForwardDiff: ForwardDiff

    function f(θ, delays, uppers)
        d = double_interval_censored(
            Gamma(exp(θ[1]), exp(θ[2])), Uniform(0.0, 1.0);
            upper = uppers, interval = 1
        )
        return logpdf(d, delays)
    end
    θ = log.([2.5, 2.0])
    delays = Constant([4.0, 6.0, 3.0])
    uppers = Constant([12.0, 9.0, 10.0])

    ref = gradient(f, AutoForwardDiff(), θ, delays, uppers)
    for mode in (Enzyme.Reverse, Enzyme.Forward)
        g = gradient(f, AutoEnzyme(; mode), θ, delays, uppers)
        @test g ≈ ref rtol = 1.0e-8
    end
end
