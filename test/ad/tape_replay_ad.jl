@testitem "A compiled ReverseDiff tape is right at new parameters" tags = [
    :ad, :reversediff_compiled,
] begin
    using CensoredDistributions, Distributions
    using EpiAwareADTools: truncated_ad_safe
    using ForwardDiff: ForwardDiff
    using ReverseDiff: ReverseDiff

    # The scenarios pass their data as `Constant`, and DifferentiationInterface
    # does not reuse a tape then. A sampler does, so record at one point and
    # replay at the others.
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
    # Recorded where the CDF takes one route, replayed where it takes another.
    scale(θ) = cdf(primary_censored(Gamma(2.0, θ[1]), Uniform(0.0, 1.0)), 1.0)
    scale_tape = ReverseDiff.compile(ReverseDiff.GradientTape(scale, [1.5]))
    for θ in ([0.1], [0.05])
        @test ReverseDiff.gradient!(scale_tape, θ) ≈
            ForwardDiff.gradient(scale, θ) rtol = 1.0e-6
    end
    # Delays given the primary events, which are parameters too. The last
    # delay is likely where some tapes are recorded and far in the tail where
    # they are replayed.
    ys = [1, 2, 5, 9]
    laws = (
        d -> daily(d; upper = 40), daily,
        d -> truncated(primary_censored(d, Uniform(0.0, 1.0)); upper = 40),
        d -> primary_censored(d, Uniform(0.0, 1.0)),
    )
    points = [
        [1.5, 0.75, 0.1, 0.5, 0.9, 0.3], [1.5, 0.25, 0.8, 0.2, 0.05, 0.6],
        [1.5, 0.07, 0.4, 0.7, 0.3, 0.2],
    ]
    for wrap in laws
        law(θ) = wrap(LogNormal(θ[1], θ[2]))
        shared(θ) = logpdf(PrimaryConditional(law(θ), θ[3:6]), ys)
        each(θ) = logpdf(
            PrimaryConditional([law(θ) for _ in ys], θ[3:6]), ys
        )
        single(θ) = logpdf(PrimaryConditional(law(θ), θ[6]), ys[4])
        for f in (shared, each, single), recorded in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
            for θ in points
                @test ReverseDiff.gradient!(tape, θ) ≈
                    ForwardDiff.gradient(f, θ) rtol = 1.0e-5
            end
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

@testitem "A compiled ReverseDiff tape of every scenario can be replayed" tags = [
    :ad, :reversediff_compiled,
] begin
    using ADFixtures: scenarios, replay_points
    using ForwardDiff: ForwardDiff
    using Random: Xoshiro
    using ReverseDiff: ReverseDiff

    rng = Xoshiro(1)
    chosen = replay_points()
    for s in scenarios()
        data = map(c -> c.data, s.contexts)
        f(θ) = s.f(θ, data...)
        # From the scenario's own point to each of these too, and back.
        points = [[s.x]; get(chosen, s.name, [])]
        for recorded in points, θ in points[2:end]
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
            replayed = ReverseDiff.gradient!(tape, θ)
            @test replayed ≈ ForwardDiff.gradient(f, θ) rtol = 1.0e-4
        end
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, s.x))
        wrong = 0
        for _ in 1:4
            θ = s.x .* exp.(0.5 .* randn(rng, length(s.x)))
            # Some points are outside what the law allows, or impossible.
            exact = try
                ForwardDiff.gradient(f, θ)
            catch err
                err isa Union{ArgumentError, DomainError} || rethrow()
                continue
            end
            isfinite(f(θ)) && all(isfinite, exact) || continue
            replayed = ReverseDiff.gradient!(tape, θ)
            wrong += !isapprox(replayed, exact; rtol = 1.0e-4, atol = 1.0e-6)
        end
        @test (s.name, wrong) == (s.name, 0)
    end
end
