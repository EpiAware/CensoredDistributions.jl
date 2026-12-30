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

# Enzyme is run with runtime activity as well, which treats a component with
# nothing fitted differently from the others.
@testitem "Gradients of a mixture with a fixed component" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    using ADTypes: AutoEnzyme
    using CensoredDistributions, Distributions
    using Enzyme: Enzyme

    const window = Uniform(0.0, 1.0)
    const fixed = LogNormal(1.0, 0.5)
    daily(d) = double_interval_censored(d, window; interval = 1.0)
    cut(d) = double_interval_censored(d, window; upper = 9.0, interval = 1.0)

    first_fixed(θ) = MixtureModel([fixed, Gamma(θ[1], 1.3)], [1 - θ[2], θ[2]])
    last_fixed(θ) = MixtureModel([Gamma(θ[1], 1.3), fixed], [θ[2], 1 - θ[2]])

    density(d) = logpdf(primary_censored(d, window), 0.7)
    probability(d) = cdf(primary_censored(d, window), 0.7)
    day(d) = logpdf(daily(d), 1.0)
    cut_days(d) = sum(logpdf(cut(d), [0.0, 1.0, 1.0]))
    days(d) = sum(logpdf(daily(d), [0.0, 1.0, 4.0]))
    # With no primary event.
    bare_day(d) = logpdf(interval_censored(d, 1.0), 2.0)
    bare_days(d) = sum(logpdf(interval_censored(d, 1.0), [0.0, 1.0, 4.0]))

    runtime = [
        (
            "$mode, runtime activity",
            AutoEnzyme(; mode = Enzyme.set_runtime_activity(mode)),
        ) for mode in (Enzyme.Reverse, Enzyme.Forward)
    ]
    θ = [2.0, 0.4]
    @testset "$name $score $mixture" for
        (name, backend) in [ADFixtures.working_backends()..., runtime...],
            mixture in (first_fixed, last_fixed),
            score in (
                density, probability, day, cut_days, days, bare_day, bare_days,
            )

        f = score ∘ mixture
        reference = ForwardDiff.gradient(f, θ)
        @test DifferentiationInterface.gradient(f, backend, θ) ≈ reference
    end
end

# The end of the support is `s * Inf`, which has no derivative in `s`.
@testitem "Gradients in the scale of a mixture" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    using CensoredDistributions, Distributions

    scaled(s) = s * MixtureModel(
        [Gamma(2.0, 1.5), LogNormal(1.0, 0.5)], [0.4, 0.6]
    )
    native(s) = MixtureModel(
        [Gamma(2.0, 1.5 * s), LogNormal(1.0 + log(s), 0.5)], [0.4, 0.6]
    )
    days = [0.0, 1.0, 3.0, 9.0]
    daily(d) = double_interval_censored(d, Uniform(0.0, 1.0); interval = 1.0)
    each(law) = sum(x -> logpdf(law, x), days)
    batched(law) = sum(logpdf(law, days))
    below(law) = sum(cdf(law, days))
    above(law) = sum(x -> logccdf(law, x), days)
    below_each(law) = sum(x -> cdf(law, x) + logcdf(law, x), days)

    @testset "$name $score $law" for
        (name, backend) in ADFixtures.working_backends(),
            law in (d -> interval_censored(d, 1.0), daily),
            score in (each, batched, below, below_each, above)

        reference = ForwardDiff.gradient(θ -> score(law(native(θ[1]))), [1.3])
        f = θ -> score(law(scaled(θ[1])))
        g = DifferentiationInterface.gradient(f, backend, [1.3])
        @test g ≈ reference
    end
end

# The lower end of `3 + s * Logistic(0, 1)` is `s * -Inf`. The truncation covers
# it, but going back through it still gives `NaN`, even if it was only compared
# with. A delay like this, scored a lag at a time as a generation time, is where
# that was found.
@testitem "Gradients in the scale of a truncated delay" tags = [
    :ad, :reversediff,
] setup = [ADHelpers] begin
    using CensoredDistributions, Distributions

    scaled(s) = truncated(3.0 + s * Logistic(0.0, 1.0); lower = 0.0)
    native(s) = truncated(Logistic(3.0, s); lower = 0.0)
    daily(d) = double_interval_censored(d, Uniform(0.0, 1.0); interval = 1.0)
    whole_days(d) = interval_censored(d, 1.0)
    bounds(d) = interval_censored(d, [0.0, 1.0, 2.0, 4.0, 20.0])
    days = [0.0, 1.0, 3.0, 9.0]
    scores = (
        law -> sum(x -> logpdf(law, x), days), law -> sum(logpdf(law, days)),
        law -> sum(x -> cdf(law, x), days), law -> sum(cdf(law, days)),
        law -> sum(x -> logcdf(law, x), days),
        law -> sum(x -> ccdf(law, x), days),
        law -> sum(x -> logccdf(law, x), days),
    )

    # Every backend for the law that is quick to compile, and ReverseDiff, which
    # had the fault, for the others.
    @testset "$name $law $i" for
        (name, backend) in ADFixtures.working_backends(),
            law in (
                startswith(name, "ReverseDiff") ?
                (bounds, daily, whole_days) : (bounds,)
            ),
            (i, score) in enumerate(scores)

        reference = ForwardDiff.gradient(θ -> score(law(native(θ[1]))), [1.3])
        f = θ -> score(law(scaled(θ[1])))
        g = DifferentiationInterface.gradient(f, backend, [1.3])
        @test g ≈ reference
    end
end
