@testsnippet DuckADHelpers begin
    using CensoredDistributions, Distributions, Random
    using ConvolvedDistributions: NumericSolver
    using DifferentiationInterface: gradient, AutoEnzyme, AutoForwardDiff,
        AutoMooncake, AutoMooncakeForward

    include(joinpath(@__DIR__, "..", "duck_exponential.jl"))

    # Scores of a delay with rate `θ[1]`, given as a duck-typed law or as the
    # matching `Exponential`. The first day starts at the delay's own minimum.
    duck(rate) = DuckExponential(rate)
    reference(rate) = Exponential(inv(rate))
    const window = Uniform(0.0, 1.0)
    const days = [0.0, 1.0, 2.0, 3.0]
    const method = NumericSolver()
    const scores = (
        d -> cdf(primary_censored(d, window; method), 1.5),
        d -> logpdf(primary_censored(d, window; method), 1.5),
        d -> logpdf(interval_censored(d, 1.0), 0.0),
        d -> sum(logpdf(interval_censored(d, 1.0), days)),
        d -> sum(
            logpdf(
                double_interval_censored(
                    d, window; interval = 1.0, upper = 8.0, method
                ), days
            )
        ),
    )
    function test_duck_gradients(backend, θ = [0.4]; rtol = 1.0e-6)
        for score in scores
            exact = gradient(θ -> score(reference(θ[1])), AutoForwardDiff(), θ)
            @test gradient(θ -> score(duck(θ[1])), backend, θ) ≈ exact rtol =
                rtol
        end
        return nothing
    end
end

@testitem "ForwardDiff gradients with duck-typed distributions" tags = [
    :ad, :forwarddiff,
] setup = [DuckADHelpers] begin
    using ForwardDiff: ForwardDiff

    test_duck_gradients(AutoForwardDiff())

    # A `Float32` law and `Float32` days.
    score(d) = sum(logpdf(interval_censored(d, 1.0f0), Float32[0, 1, 2]))
    gradients = map((duck, reference)) do law
        return ForwardDiff.gradient(θ -> score(law(θ[1])), Float32[0.4])
    end
    @test first(gradients) ≈ last(gradients) rtol = 1.0e-6
end

@testitem "Mooncake gradients with duck-typed distributions" tags = [
    :ad, :mooncake, :mooncake_reverse, :mooncake_forward,
] setup = [DuckADHelpers] begin
    using ForwardDiff: ForwardDiff
    using Mooncake: Mooncake

    foreach(test_duck_gradients, (AutoMooncake(), AutoMooncakeForward()))
end

@testitem "Enzyme gradients with duck-typed distributions" tags = [
    :ad, :enzyme, :enzyme_reverse, :enzyme_forward,
] setup = [DuckADHelpers] begin
    using Enzyme: Enzyme
    using ForwardDiff: ForwardDiff

    for mode in (Enzyme.Reverse, Enzyme.Forward)
        test_duck_gradients(AutoEnzyme(; mode))
    end
end
