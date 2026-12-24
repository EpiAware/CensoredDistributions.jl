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
    continuous(θ, obs) = sum(obs) do x
        delay = MixtureModel([parts(θ)...], weights(θ))
        logpdf(primary_censored(delay, window), x)
    end
    by_part(law) = (θ, obs) -> sum(obs) do x
        log(sum(weights(θ) .* pdf.(law.(collect(parts(θ))), x)))
    end
    by_day = by_part(daily)
    by_time = by_part(delay -> primary_censored(delay, window))

    @testset "$name $f" for (name, backend) in ADFixtures.working_backends(),
            (f, exact, obs) in (
                (each, by_day, obs), (batched, by_day, obs),
                (continuous, by_time, obs .+ 0.5),
            )
        reference = ForwardDiff.gradient(θ -> exact(θ, obs), θ)
        @test f(θ, obs) ≈ exact(θ, obs)
        g = DifferentiationInterface.gradient(f, backend, θ, Constant(obs))
        @test g ≈ reference rtol = 1.0e-5
    end
end
