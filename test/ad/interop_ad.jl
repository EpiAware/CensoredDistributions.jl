@testitem "ForwardDiff through censored Modified and Composed delays" tags = [
    :ad, :forwarddiff,
] begin
    # Gradients of censored log densities over the inner delay's parameters,
    # for ModifiedDistributions laws and a ComposedDistributions chain
    # marginal, checked against central finite differences.
    using ADTypes: AutoForwardDiff
    using CensoredDistributions
    using ComposedDistributions: Sequential, observed_distribution
    using DifferentiationInterface: gradient
    using Distributions
    using ModifiedDistributions: affine, gate, modify, thin, weight
    import ForwardDiff

    function central_diff(f, θ; h = 1.0e-6)
        return map(eachindex(θ)) do i
            e = zeros(length(θ))
            e[i] = h
            (f(θ .+ e) - f(θ .- e)) / (2h)
        end
    end

    U = Uniform(0.0, 1.0)
    cases = [
        "weight" => θ -> logpdf(
            primary_censored(weight(LogNormal(θ[1], θ[2]), 2.0), U), 3.0
        ),
        "thin" => θ -> logpdf(
            double_interval_censored(
                thin(LogNormal(θ[1], θ[2]), 0.7); upper = 10, interval = 1
            ),
            3.0,
        ),
        "affine" => θ -> logpdf(
            primary_censored(affine(LogNormal(θ[1], 0.5); shift = θ[2], scale = 1.0), U),
            3.0,
        ),
        "modify" => θ -> logpdf(
            double_interval_censored(modify(LogNormal(θ[1], θ[2]), 0.5); interval = 1),
            2.0,
        ),
        "gate" => θ -> logpdf(
            double_interval_censored(
                gate(Weibull(θ[1], θ[2]), 1.0, 3.0); upper = 10, interval = 1
            ),
            2.0,
        ),
        "composed chain" => θ -> logpdf(
            double_interval_censored(
                observed_distribution(
                    Sequential(Gamma(θ[1], 1.0), LogNormal(θ[2], 0.4))
                );
                upper = 15, interval = 1,
            ),
            4.0,
        ),
    ]
    θs = Dict(
        "weight" => [1.0, 0.5], "thin" => [1.0, 0.5], "affine" => [1.0, 0.5],
        "modify" => [1.0, 0.5], "gate" => [1.5, 2.0], "composed chain" => [2.0, 0.5],
    )
    for (name, f) in cases
        θ = θs[name]
        g = gradient(f, AutoForwardDiff(), θ)
        @test all(isfinite, g)
        @test g ≈ central_diff(f, θ) rtol = 1.0e-5 atol = 1.0e-7
    end
end

@testitem "ForwardDiff through censored_logmass" tags = [:ad, :forwarddiff] begin
    using ADTypes: AutoForwardDiff
    using CensoredDistributions
    using CensoredDistributions: censored_logmass
    using DifferentiationInterface: gradient
    using Distributions
    using ModifiedDistributions: gate
    import ForwardDiff

    function central_diff(f, θ; h = 1.0e-6)
        return map(eachindex(θ)) do i
            e = zeros(length(θ))
            e[i] = h
            (f(θ .+ e) - f(θ .- e)) / (2h)
        end
    end
    U = Uniform(0.0, 1.0)
    cases = [
        θ -> censored_logmass(primary_censored(Gamma(θ[1], θ[2]), U), 1.0, 3.0),
        θ -> censored_logmass(primary_censored(Gamma(θ[1], θ[2]), U), 8.0, 9.0),
        θ -> censored_logmass(primary_censored(LogNormal(θ[1], θ[2]), U), 2.0, Inf),
        θ -> censored_logmass(
            primary_censored(gate(Weibull(θ[1], θ[2]), 1.0, 3.0), U), 2.0, Inf
        ),
    ]
    θs = ([2.0, 1.5], [2.0, 1.5], [1.0, 0.5], [1.5, 2.0])
    for (f, θ) in zip(cases, θs)
        g = gradient(f, AutoForwardDiff(), θ)
        @test all(isfinite, g)
        @test g ≈ central_diff(f, θ) rtol = 1.0e-5 atol = 1.0e-7
    end
end
