# Julia cannot infer a mixture of different families, so it cannot be one of
# the scenarios. This covers every backend, and runs in the first one's job.
@testitem "Gradients of a mixture of different families" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    using CensoredDistributions, Distributions

    window = Uniform(0.0, 1.0)
    daily(delay) = double_interval_censored(delay, window; interval = 1.0)
    parts(θ) = (Gamma(θ[1], θ[2]), LogNormal(θ[3], 0.5), Weibull(2.0, θ[4]))
    weights(θ) = [θ[5], 0.7 - θ[5], 0.3]
    θ = [2.0, 1.5, 1.2, 3.0, 0.4]
    obs = [0.0, 2.0, 5.0, 12.0]

    each(θ, obs) = sum(
        x -> logpdf(daily(MixtureModel([parts(θ)...], weights(θ))), x), obs
    )
    batched(θ, obs) = sum(
        logpdf(daily(MixtureModel([parts(θ)...], weights(θ))), obs)
    )
    by_part(θ, obs) = sum(obs) do x
        log(sum(weights(θ) .* pdf.(daily.(collect(parts(θ))), x)))
    end
    reference = ForwardDiff.gradient(θ -> by_part(θ, obs), θ)

    @testset "$name $f" for (name, backend) in ADFixtures.working_backends(),
            f in (each, batched)
        @test f(θ, obs) ≈ by_part(θ, obs)
        g = DifferentiationInterface.gradient(f, backend, θ, Constant(obs))
        @test g ≈ reference rtol = 1.0e-6
    end
end
