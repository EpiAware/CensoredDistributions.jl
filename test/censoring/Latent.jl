@testsnippet LatentLaws begin
    # Every kind of law with a latent form, with values to score.
    const LATENT_LAWS = [
        (primary_censored(DELAY, DAY), (1.0, 2.5, 4.0)),
        (primary_censored(Weibull(2.0, 1.5), Uniform(0, 2)), (1.0, 2.5, 4.0)),
        (truncated(primary_censored(DELAY, DAY); upper = 10), (1.0, 2.5, 4.0)),
        (daily(), 0.0:6.0),
        (daily(; upper = 10), 0.0:9.0),
        (daily(DELAY, Uniform(0, 3); upper = 12), 0.0:11.0),
        # The lower bound is near the mode of the delay, so the mass kept
        # depends strongly on the primary.
        (daily(LogNormal(1.0, 0.5); lower = 2.0, upper = 6.0), 0.0:6.0),
        (
            daily(LogNormal(1.0, 0.5), Uniform(0, 3); lower = 2.0, upper = 8.0),
            0.0:8.0,
        ),
        (
            daily(truncated(Normal(4.0, 1.5); lower = 0.0); upper = 10.0),
            0.0:9.0,
        ),
        (daily(Normal(2.0, 1.0); lower = 0.0, upper = 10.0), 0.0:9.0),
        (daily(Normal(2.0, 1.0)), -3.0:6.0),
        (
            interval_censored(
                truncated(primary_censored(DELAY, DAY); upper = 10.0),
                [0.0, 1.0, 2.5, 5.0, 10.0]
            ),
            (0.0, 1.5, 3.0, 5.0),
        ),
        # Delays in whole days.
        (daily(Poisson(3.0)), 0.0:6.0),
        (daily(Poisson(3.0); lower = 1.0, upper = 6.0), 0.0:6.0),
        (daily(DiscreteUniform(1, 3)), 0.0:4.0),
        (
            interval_censored(primary_censored(Poisson(3.0), DAY), [0, 1, 3]),
            0.0:4.0,
        ),
    ]
end

@testitem "latent is the joint law of the primary and observed times" setup = [
    CensoringSetup, LatentLaws,
] begin
    for (d, _) in LATENT_LAWS
        ld = latent(d)
        @test ld isa Distribution{Multivariate, Continuous}
        @test length(ld) == 2
        @test eltype(typeof(ld)) == Float64
        @test params(ld) == params(d)
        # `marginal` undoes `latent`, and each leaves its own result alone.
        @test marginal(ld) === marginal(d) === d
        @test latent(ld) === ld
        @test get_primary_event(ld) === get_primary_event(d)
        @test get_primary_event(ld) === PrimaryEvent(d)
        @test get_dist(ld) === get_dist(PrimaryConditional(d, 0.5))
    end
    @test get_dist(latent(daily())) === DELAY

    ld = latent(primary_censored(DELAY, DAY))
    @test insupport(ld, [0.5, 2.0])
    @test insupport(ld, (primary = 0.5, observed = 2.0))
    # The primary is outside its window, or after the observed time.
    @test !insupport(ld, [1.5, 2.0])
    @test !insupport(ld, [0.5, 0.2])
    @test !insupport(ld, (primary = 0.5, observed = 0.2))
    for x in ([0.5], [0.5, 2.0, 99.0])
        @test_throws DimensionMismatch logpdf(ld, x)
    end
end

@testitem "the conditional averages over the primary to the marginal" setup = [
    CensoringSetup, LatentLaws,
] begin
    for (d, ys) in LATENT_LAWS
        primary = get_primary_event(d)
        for y in ys
            # Where the delay, or a day, starts or ends as the primary moves.
            breaks = (0.5:0.5:2.5..., mod(y, 1), y)
            average(f) = average_over(primary; breaks) do p
                return f(PrimaryConditional(d, p), y)
            end
            @test average(pdf) ≈ pdf(d, y) atol = 1.0e-9
            # The conditional of a recorded law has no cdf.
            d isa CensoredDistributions.PrimaryCensored || continue
            @test average(cdf) ≈ cdf(d, y) atol = 1.0e-9
        end
    end
end

@testitem "the joint density is the primary's times the conditional" setup = [
    CensoringSetup, LatentLaws,
] begin
    for (d, ys) in LATENT_LAWS, p in (0.1, 0.3, 0.9), y in ys
        ld = latent(d)
        given = logpdf(PrimaryConditional(d, p), y)
        @test logpdf(PrimaryConditional(ld, p), y) == given
        joint = logpdf(get_primary_event(d), p) + given
        @test logpdf(ld, [p, y]) ≈ joint
        # Named times are matched by name, in either order.
        @test logpdf(ld, (primary = p, observed = y)) ≈ joint
        @test logpdf(ld, (observed = y, primary = p)) ≈ joint
    end
end

@testitem "given its primary, a bare law is the delay moved by it" setup = [
    CensoringSetup,
] begin
    p = 0.3
    d = primary_censored(DELAY, DAY)
    given = PrimaryConditional(d, p)
    for f in (pdf, logpdf, cdf, logcdf, ccdf, logccdf), y in (0.2, 1.0, 5.4)
        @test f(given, y) ≈ f(DELAY, y - p)
        @test f(PrimaryConditional(latent(d), p), y) == f(given, y)
    end
    @test quantile(given, 0.5) ≈ p + quantile(DELAY, 0.5)
    @test mean(given) ≈ p + mean(DELAY)
    @test extrema(given) == (p, Inf)
    @test insupport(given, 3.0)
    @test !insupport(given, 0.2)
    @test follows_cdf(given, rand(Xoshiro(1), given, 5_000))
end

@testitem "given its primary, a law keeps its bounds and its days" setup = [
    CensoringSetup,
] begin
    # Support, with one value inside it and two outside.
    bounded = truncated(primary_censored(DELAY, DAY); lower = 2.0, upper = 10.0)
    cases = (
        (daily(; upper = 10), 0.7, (0, 9), 3.0, (-1.0, 10.0)),
        (bounded, 0.7, (2, 10), 3.0, (1.9, 10.1)),
        # A primary after the lower bound raises it.
        (bounded, 2.5, (2.5, 10), 3.0, (2.2, 10.1)),
    )
    for (d, p, support, inside, outside) in cases
        given = PrimaryConditional(d, p)
        @test extrema(given) == support
        @test insupport(given, inside)
        for y in outside
            @test !insupport(given, y)
            @test logpdf(given, y) == -Inf
        end
        draws = rand(Xoshiro(1), given, 500)
        @test all(y -> isfinite(logpdf(given, y)), draws)
        # These have no closed form, so they say so.
        @test_throws ArgumentError cdf(given, 3.0)
        @test_throws ArgumentError quantile(given, 0.5)
        @test_throws ArgumentError mean(given)
    end

    # The secondary event cannot come before the primary, so a day that ends
    # by the primary is impossible and one that holds it is not.
    d = daily(DELAY, Uniform(0, 3); upper = 12)
    for (p, y, possible) in (
            (0.0, 0.0, true), (0.99, 0.0, true), (0.5, 1.0, true),
            (1.0, 1.0, true), (1.99, 1.0, true), (2.0, 1.0, false),
            (2.5, 1.0, false),
        )
        @test isfinite(logpdf(PrimaryConditional(d, p), y)) == possible
    end

    # The last boundary has no end, and a draw past it is still that boundary.
    d = interval_censored(primary_censored(DELAY, DAY), [0.0, 1.0, 2.5, 5.0])
    given = PrimaryConditional(d, 0.5)
    @test all(in(d.boundaries), rand(Xoshiro(7), given, 200))
    @test all(in(d.boundaries), rand(Xoshiro(7), latent(d), 200) .|> last)
end

@testitem "nested truncations keep the tighter bounds" setup = [
    CensoringSetup,
] begin
    using CensoredDistributions: _unwrap_primary_censored

    d = truncated(primary_censored(DELAY, DAY); lower = 2.0)
    inner = _unwrap_primary_censored(truncated(d; upper = 8.0))
    @test (inner.lower, inner.upper) == (2.0, 8.0)
end

@testitem "given its primary, a delay in whole days is recorded exactly" setup = [
    CensoringSetup,
] begin
    # An infection at the start or end of the window puts every delay on a day.
    for delay in (Dirac(2), DiscreteUniform(1, 3), Poisson(3.0)),
            upper in (nothing, 5), p in (0.0, 0.7, 1.0)

        given = PrimaryConditional(daily(delay; upper), p)
        kept = upper === nothing ? 1 : cdf(primary_censored(delay, DAY), upper)
        for day in 0:6
            n = day - floor(Int, p)
            recorded = upper === nothing || n + p < upper
            chance = recorded ? pdf(delay, n) / kept : 0
            @test pdf(given, day) ≈ chance atol = 1.0e-14
            @test insupport(given, day) == (chance > 0)
        end
        draws = rand(Xoshiro(1), given, 100)
        @test minimum(given) == minimum(draws)
        @test maximum(draws) <= maximum(given)
        @test insupport(given, min(maximum(given), 100))
    end
end

@testitem "records scored together sum the records scored apart" setup = [
    CensoringSetup, LatentLaws,
] begin
    apart(ds, ps, ys) = sum(logpdf.(PrimaryConditional.(ds, ps), ys))

    # Records that share a law.
    for (d, ys) in LATENT_LAWS
        ys = [ys...][1:3]
        ps = [0.2, 0.5, 0.9]
        together = PrimaryConditional(d, ps)
        @test length(together) == 3
        @test logpdf(together, ys) ≈ apart(Ref(d), ps, ys)
        @test logpdf(PrimaryConditional(latent(d), ps), ys) ==
            logpdf(together, ys)
        @test_throws DimensionMismatch logpdf(together, ys[1:2])
    end

    # Records with a law each.
    ds = [
        daily(; upper = 8),
        double_interval_censored(
            DELAY, Uniform(0, 3); upper = 12, interval = 3
        ),
        double_interval_censored(
            DELAY, Uniform(0, 2); upper = 10, interval = 2
        ),
    ]
    ps = [0.3, 1.2, 0.8]
    ys = [0.0, 6.0, 4.0]
    together = PrimaryConditional(ds, ps)
    @test length(together) == 3
    @test eltype(together) == Float64
    @test logpdf(together, ys) ≈ apart(ds, ps, ys)
    @test pdf(together, ys) ≈ exp(apart(ds, ps, ys))
    @test_throws DimensionMismatch PrimaryConditional(ds, [0.1, 0.2])
    @test_throws DimensionMismatch logpdf(together, [1.0, 2.0])

    for given in (together, PrimaryConditional(ds[1], ps))
        draw = rand(Xoshiro(3), given)
        @test length(draw) == 3
        @test insupport(given, draw)
        @test !insupport(given, draw[1:2])
    end

    # One impossible record makes them all impossible, as does a delay so long
    # that its mass underflows.
    d = daily(DELAY, Uniform(0, 3); upper = 10)
    @test logpdf(PrimaryConditional(d, [2.5, 0.3]), [0.0, 5.0]) == -Inf
    @test logpdf(PrimaryConditional(d, [0.5]), [190.0]) == -Inf
    @test logpdf(PrimaryConditional(d, 0.5), 190.0) == -Inf
end

@testitem "PrimaryEvent is the product of the records' primary events" setup = [
    CensoringSetup,
] begin
    ds = [daily(; upper = 8), daily(DELAY, Uniform(0, 3); upper = 12)]
    primaries = PrimaryEvent(ds)
    @test length(primaries) == 2
    @test logpdf(primaries, [0.4, 1.7]) ≈ -log(3)
    # A uniform prior is flat over the windows.
    @test logpdf(primaries, [0.1, 2.9]) == logpdf(primaries, [0.4, 1.7])
    @test logpdf(primaries, [1.7, 0.4]) == -Inf
    draw = rand(Xoshiro(1), primaries)
    @test 0 <= draw[1] <= 1 && 0 <= draw[2] <= 3
    @test length(PrimaryEvent(ds[1:1])) == 1
end

@testitem "PrimaryEvent of one law and a number of records" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: ExponentiallyTilted

    for window in (Uniform(0, 3), ExponentiallyTilted(0.0, 3.0, 0.8))
        d = daily(DELAY, window; upper = 12)
        ps = [0.4, 1.7, 2.9]
        shared = @inferred PrimaryEvent(d, 3)
        @test logpdf(shared, ps) ≈ logpdf(PrimaryEvent([d, d, d]), ps)
        @test logpdf(shared, [0.4, 1.7, 3.1]) == -Inf
        @test PrimaryEvent(latent(d), 3) == shared
        @test all(p -> 0 <= p <= 3, rand(Xoshiro(1), shared))
        # The type says that the records share a law, which samplers use.
        @test typeof(shared) != typeof(PrimaryEvent([d, d, d]))
    end
end

@testitem "latent draws are labelled and follow the marginal" setup = [
    CensoringSetup, LatentLaws,
] begin
    for (d, _) in LATENT_LAWS
        ld = latent(d)
        draws = rand(Xoshiro(1), ld, 5_000)
        @test all(x -> keys(x) == (:primary, :observed), draws)
        @test all(x -> isfinite(logpdf(ld, x)), draws)
        @test follows_cdf(d, last.(draws))
        # Truncation favours an early primary, and the mean allows for it.
        spread = std(get_primary_event(d)) / sqrt(5_000)
        @test abs(mean(first.(draws)) - mean(ld)[1]) < 4 * spread
    end

    ld = latent(primary_censored(DELAY, DAY))
    @test rand(Xoshiro(7), ld) isa NamedTuple
    @test rand(Xoshiro(7), ld, 3) == rand(Xoshiro(7), ld, Int32(3))
    @test length(rand(ld, 4)) == length(rand(ld, Int32(4))) == 4

    # Much of this primary window is after the upper bound.
    d = daily(LogNormal(1.0, 0.5), Uniform(0.0, 6.0); upper = 3.0)
    draws = rand(Xoshiro(1), latent(d), 200)
    @test all(x -> 0 <= x.primary < 3 && 0 <= x.observed < 3, draws)

    # No delay reaches the bound from this primary, so a draw gives up.
    d = double_interval_censored(
        Uniform(0.0, 0.1), DAY; lower = 0.5, interval = 0.5
    )
    @test_throws ErrorException rand(Xoshiro(1), PrimaryConditional(d, 0.0))
end

@testitem "latent moments are those of the primary and observed times" setup = [
    CensoringSetup,
] begin
    bare = latent(primary_censored(DELAY, DAY))
    @test mean(bare) ≈ [mean(DAY), mean(DAY) + mean(DELAY)]
    @test var(bare) ≈ [var(DAY), var(DAY) + var(DELAY)]
    @test std(bare) ≈ sqrt.(var(bare))
    @test median(bare) ≈ [median(DAY), median(marginal(bare))]

    # The observed moments are sums over the days.
    d = daily(; upper = 10)
    ld = latent(d)
    masses = pdf(d, 0.0:9.0)
    exact_mean = sum((0:9) .* masses)
    @test mean(ld)[2] ≈ exact_mean
    @test var(ld)[2] ≈ sum((0:9) .^ 2 .* masses) - exact_mean^2
    @test median(ld)[2] ≈ median(d)
    @test median(ld) == median(ld)

    # Tight bounds favour an early primary.
    window = Uniform(0.0, 3.0)
    tight = latent(daily(LogNormal(1.0, 0.5), window; lower = 2.0, upper = 5.0))
    @test mean(tight)[1] < mean(window) - 0.1
    @test median(tight)[1] < median(window) - 0.1

    # With no interval, and far in the tail, against closed forms. The delay
    # past the bound is exponential, and weights a primary at `p` by `exp(p)`.
    far = latent(double_interval_censored(Exponential(1.0), DAY; lower = 40))
    @test mean(far) ≈ [1 / (exp(1) - 1), 41]
    @test var(far)[2] ≈ 1

    # Boundaries leave out no mass, so they do not favour any primary.
    cut = latent(interval_censored(primary_censored(DELAY, window), [0, 4, 8]))
    @test mean(cut) ≈ [mean(window), mean(marginal(cut))]
    draws = rand(Xoshiro(1), tight, 20_000)
    @test mean(first.(draws)) ≈ mean(tight)[1] atol = 0.03
    @test mean(last.(draws)) ≈ mean(tight)[2] atol = 0.03
end

@testitem "latent forms refuse laws without a primary event" setup = [
    CensoringSetup,
] begin
    # Truncating the recorded value is not the same as truncating the time.
    outside = truncated(
        interval_censored(primary_censored(Gamma(2.0, 1.5), DAY), 2.0);
        upper = 5.0
    )
    @test get_primary_event(outside) == DAY
    for d in (DELAY, interval_censored(DELAY, 1.0), outside)
        @test_throws ArgumentError latent(d)
        @test_throws ArgumentError PrimaryConditional(d, 0.5)
        @test_throws ArgumentError logpdf(PrimaryConditional([d], [0.5]), [3.0])
        d === outside || @test_throws ArgumentError PrimaryEvent(d)
    end
end

@testitem "Conditional survival of a count delay truncated from below" begin
    using Distributions

    law = Poisson(3.0)
    delay = truncated(law; lower = 1)
    d = PrimaryConditional(primary_censored(delay, Uniform(0, 1)), 0.25)
    for k in 0:4
        exact = min(ccdf(law, k) / ccdf(law, 0), 1)
        @test ccdf(d, k + 0.25) ≈ exact
        @test logccdf(d, k + 0.25) ≈ log(exact) atol = 1.0e-12
        @test cdf(d, k + 0.25) + ccdf(d, k + 0.25) ≈ 1
    end
end
