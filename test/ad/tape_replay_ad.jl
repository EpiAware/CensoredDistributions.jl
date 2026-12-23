@testitem "A compiled ReverseDiff tape is right at new parameters" tags = [
    :ad, :reversediff_compiled,
] begin
    using CensoredDistributions, Distributions
    using EpiAwareADTools: truncated_ad_safe
    using ForwardDiff: ForwardDiff
    using ReverseDiff: ReverseDiff

    # The scenarios pass their data as `Constant`, and DifferentiationInterface
    # does not reuse a tape then. A sampler does, so record at one point and
    # replay at the others. No probability underflows at these points: a tape
    # keeps the branch it was recorded in, so it is wrong across that change.
    daily(law; lower = nothing, upper = nothing) = double_interval_censored(
        law, Uniform(0.0, 1.0); interval = 1, lower, upper
    )
    weekly(law) = interval_censored(law, 7)
    positive = [[2.0, 1.5], [1.2, 0.6], [3.0, 1.0], [0.8, 2.5]]
    delays = (Gamma, Weibull, LogNormal)
    cases = [
        (
            (θ -> daily(law(θ[1], θ[2]); upper), positive)
                for law in delays, upper in (nothing, 60)
        )...,
        (θ -> weekly(Poisson(θ[1])), [[9.0], [4.0], [20.0]]),
        (
            θ -> weekly(truncated_ad_safe(Poisson(θ[1]); upper = 24)),
            [[9.0], [4.0], [20.0]],
        ),
        (
            θ -> weekly(NegativeBinomial(θ[1], θ[2])),
            [[3.0, 0.2], [6.0, 0.5], [2.0, 0.1]],
        ),
        (θ -> weekly(Binomial(30, θ[1])), [[0.3], [0.1], [0.6]]),
    ]
    # A lower bound above the median at some points and below it at others.
    for law in delays, (lower, upper) in ((5, nothing), (5, 20), (1, 60))
        f(θ) = logpdf(daily(law(θ[1], θ[2]); lower, upper), 6)
        for recorded in positive, θ in positive
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
            @test ReverseDiff.gradient!(tape, θ) ≈
                ForwardDiff.gradient(f, θ) rtol = 1.0e-6
        end
    end
    # Recorded where a day has plenty of mass and replayed where it has little,
    # and the other way round. The two are scored differently.
    for (law, y, points) in (
            (LogNormal, 12, [[1.5, 0.75], [1.5, 0.25], [1.5, 0.15]]),
            (LogNormal, 2, [[1.5, 0.75], [2.5, 0.25]]),
            (Gamma, 15, [[2.0, 1.5], [2.0, 0.8]]),
        )
        f(θ) = logpdf(daily(law(θ[1], θ[2])), y)
        for recorded in points, θ in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
            @test ReverseDiff.gradient!(tape, θ) ≈
                ForwardDiff.gradient(f, θ) rtol = 1.0e-5
        end
    end
    for (build, points) in cases, y in (0, 3, 7)
        one(θ) = logpdf(build(θ), y)
        batch(θ) = sum(logpdf(build(θ), [y, 1]))
        for f in (one, batch), recorded in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
            for θ in points
                @test ReverseDiff.gradient!(tape, θ) ≈
                    ForwardDiff.gradient(f, θ) rtol = 1.0e-6
            end
        end
    end
end
