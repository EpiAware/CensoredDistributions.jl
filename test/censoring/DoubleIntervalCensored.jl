@testitem "double_interval_censored is its three steps in order" setup = [
    CensoringSetup,
] begin
    using CensoredDistributions: IntervalCensored, PrimaryCensored

    window = Uniform(0, 2)
    pc = primary_censored(DELAY, window)
    cases = (
        (;) => pc,
        (; lower = nothing, upper = nothing, interval = nothing) => pc,
        (; upper = 10.0) => truncated(pc; upper = 10.0),
        (; lower = 2.0, upper = 8.0) => truncated(pc, 2.0, 8.0),
        (; interval = 0.25) => interval_censored(pc, 0.25),
        (; upper = 8.0, interval = 0.25) =>
            interval_censored(truncated(pc; upper = 8.0), 0.25),
        (; lower = 1.0, upper = 8.0, interval = 0.25) =>
            interval_censored(truncated(pc, 1.0, 8.0), 0.25),
        (; interval = [0, 1, 5]) => interval_censored(pc, [0, 1, 5]),
        (; lower = 1.0, upper = 8.0, interval = [1, 2, 7]) =>
            interval_censored(truncated(pc, 1.0, 8.0), [1, 2, 7]),
    )
    for (kwargs, by_hand) in cases
        d = double_interval_censored(DELAY, window; kwargs...)
        @test typeof(d) == typeof(by_hand)
        @test params(d) == params(by_hand)
        @test extrema(d) == extrema(by_hand)
        for x in (0.5, 2.1, 5.9, 12.0)
            @test logpdf(d, x) == logpdf(by_hand, x)
        end
    end
end

@testitem "a very fine interval and a very late bound change nothing" setup = [
    CensoringSetup,
] begin
    delay = LogNormal(0.5, 1.0)
    d = double_interval_censored(delay, DAY)
    late = double_interval_censored(delay, DAY; upper = 1.0e8)
    width = 1.0e-5
    fine = double_interval_censored(delay, DAY; interval = width)
    for x in (0.5, 1.0, 2.0, 3.0)
        @test logpdf(late, x) ≈ logpdf(d, x)
        @test logpdf(fine, x) - log(width) ≈ logpdf(d, x) atol = 1.0e-4
    end
end

@testitem "the type of a law is known from its parameters' types" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver

    # A model passes the parameters at run time, so nothing is constant.
    for method in (AnalyticalSolver(), NumericSolver())
        pc(shape, scale) = primary_censored(Gamma(shape, scale), DAY; method)
        full(shape, scale, upper) =
            daily(Gamma(shape, scale); upper = float(upper), method)
        for (build, args) in ((pc, (2.0, 1.5)), (full, (2.0, 1.5, 10)))
            @test isconcretetype(only(Base.return_types(build, typeof(args))))
        end
    end
end

@testitem "per-record bounds score each record on its own bound" setup = [
    CensoringSetup,
] begin
    delay = Gamma(2.0, 2.0)
    uppers = [12, 9, 10]
    x = [4, 6, 3]
    d = daily(delay; upper = uppers)
    per_record = [daily(delay; upper) for upper in uppers]
    @test d isa MultivariateDistribution
    @test length(d) == 3
    @test logpdf(d, x) ≈ sum(logpdf.(per_record, x))
    @test pdf(d, x) ≈ prod(pdf.(per_record, x))
    # A record beyond its own bound scores -Inf, within another's it does not.
    @test logpdf(d, [4, 9, 3]) == -Inf
    @test isfinite(logpdf(d, [9, 4, 3]))

    draws = rand(Xoshiro(1), d, 500)
    @test size(draws) == (3, 500)
    @test all(draws .< uppers)

    # A scalar bound is shared; vector lower and upper pair by record.
    lowers = [0.0, 1.0]
    shared = daily(delay; lower = lowers, upper = 10)
    @test logpdf(shared, [2, 2]) ≈
        sum(logpdf(daily(delay; lower, upper = 10), 2) for lower in lowers)
    paired = double_interval_censored(
        delay, DAY; lower = lowers, upper = [8, 10]
    )
    pc = primary_censored(delay, DAY)
    @test logpdf(paired, [2.5, 3.5]) ≈
        logpdf(truncated(pc, 0.0, 8), 2.5) + logpdf(truncated(pc, 1.0, 10), 3.5)
    @test_throws DimensionMismatch double_interval_censored(
        delay, DAY; lower = lowers, upper = [8, 9, 10]
    )
end

@testitem "a vector of intervals is boundaries, not one width per record" setup = [
    CensoringSetup,
] begin
    # `lower` and `upper` pair a vector with the records. `interval` does not,
    # even for one entry per record in a call that would allow it.
    uppers, interval, x = [10, 12, 14], [1, 2, 7], [1, 2, 7]
    d = double_interval_censored(
        DELAY, DAY; lower = 1, upper = uppers, interval
    )
    by_hand = [
        interval_censored(
            truncated(primary_censored(DELAY, DAY), 1, upper), interval
        ) for upper in uppers
    ]
    @test logpdf(d, x) ≈ sum(logpdf.(by_hand, x))
    @test isfinite(logpdf(d, x))
    one_law = double_interval_censored(DELAY, DAY; lower = 1, interval)
    @test one_law isa UnivariateDistribution
    @test sum(pdf(one_law, interval)) ≈ 1

    # Without `lower`, widths start above the smallest delay, so they stop.
    @test_throws "first interval boundary" double_interval_censored(
        DELAY, DAY; interval
    )
end

@testitem "DoubleIntervalCensored far upper tail matches a reference" begin
    using ConvolvedDistributions: ExponentiallyTilted
    using Distributions, QuadGK

    # Gamma(2, θ) survival in closed form, and the window weight of a
    # uniform (r = 0) or exponentially tilted primary event on [0, 1].
    surv(t, θ) = t <= 0 ? one(t) : (1 + t / θ) * exp(-t / θ)
    weight(u, r) = iszero(r) ? one(u) : r * exp(r * u) / expm1(r)
    function ref_surv(x, θ, r)
        return quadgk(
            u -> surv(x - u, θ) * weight(u, r), big(0), big(1);
            rtol = big(1.0e-40)
        )[1]
    end
    ref_logmass(x, θ, r) = log(ref_surv(x, θ, r) - ref_surv(x + 1, θ, r))

    setprecision(BigFloat, 256) do
        θ = 1.5
        for (pe, r) in (
                (Uniform(0.0, 1.0), 0.0),
                (ExponentiallyTilted(0.0, 1.0, 0.5), 0.5),
            )
            d = double_interval_censored(Gamma(2, θ), pe; interval = 1)
            xs = [3.0, 20.0, 50.0, 60.0]
            refs = [Float64(ref_logmass(big(x), big(θ), big(r))) for x in xs]
            @test all(isfinite, logpdf.(d, xs))
            @test logpdf.(d, xs) ≈ refs rtol = 1.0e-10
            @test logpdf(d, xs) ≈ refs rtol = 1.0e-10
        end
    end
end

@testitem "Tilted primary closed forms agree with quadrature" begin
    using Distributions
    using ConvolvedDistributions: ExponentiallyTilted, NumericSolver

    for delay in (
                Gamma(2.0, 1.5), Exponential(2.0), Normal(3.0, 1.0),
                Weibull(1.5, 3.0), LogNormal(1.0, 0.6), LogLogistic(3.0, 2.5),
            ),
            r in (-1.0, 0.5, 2.0)

        pe = ExponentiallyTilted(0.0, 1.0, r)
        closed = primary_censored(delay, pe)
        quad = primary_censored(delay, pe; method = NumericSolver())
        for x in (0.5, 2.0, 4.0, 8.0, 30.0)
            @test cdf(closed, x) ≈ cdf(quad, x) atol = 1.0e-7
            @test logccdf(closed, x) ≈ logccdf(quad, x) atol = 1.0e-7
            @test pdf(closed, x) ≈ pdf(quad, x) atol = 1.0e-7
            @test logpdf(closed, x) ≈ logpdf(quad, x) rtol = 1.0e-6
        end
    end
end

@testitem "Tilted scores in Float32 match exact values" begin
    using ConvolvedDistributions: ExponentiallyTilted
    using Distributions

    # `Gamma(0.6, 3)` with the tilted event below, by quadrature with 170 bits:
    # the log survival at each point and the log mass of the day after it.
    exact = (
        (2.0f0, -0.9073130708347406, -1.9152236796064859),
        (5.0f0, -2.1859207629745065, -3.3122899716202214),
        (7.0f0, -2.9615870451999093, -4.118013918456039),
        (9.0f0, -3.7124226974285977, -4.887532502662925),
        (14.0f0, -5.5324916508468895, -6.733689632998202),
    )
    event = ExponentiallyTilted(0.0f0, 1.0f0, 1.2f0)
    delay = primary_censored(Gamma(0.6f0, 3.0f0), event)
    for (x, above, day) in exact
        @test logccdf(delay, x) isa Float32
        @test logccdf(delay, x) ≈ above rtol = 1.0e-5
        @test logpdf(interval_censored(delay, 1), x) ≈ day rtol = 1.0e-5
    end
end

@testitem "A truncation that keeps no mass makes every value impossible" begin
    using Distributions, Random

    # The delay is at least 999 days, so none of it is seen by day 10.
    pe = Uniform(0, 1)
    ys = [6.0, 7.0]
    ps = [0.2, 0.8]
    delay = Uniform(999, 1001)
    for interval in (nothing, 1)
        d = double_interval_censored(delay, pe; upper = 10, interval)
        @test logpdf(d, 7.0) == -Inf
        @test pdf(d, 7.0) == 0
        @test logpdf(PrimaryConditional(d, 0.5), 7.0) == -Inf
        @test logpdf(PrimaryConditional(d, ps), ys) == -Inf
        @test logpdf(latent(d), [0.5, 7.0]) == -Inf
        @test_throws ArgumentError rand(Xoshiro(1), d)
    end
    d = double_interval_censored(delay, pe; upper = 10, interval = 1)
    @test logpdf(d, ys) == [-Inf, -Inf]
    @test pdf(d, ys) == [0, 0]
end

@testitem "A truncation whose kept mass underflows can be scored and drawn" setup = [
    CensoringSetup,
] begin
    # The mass below day 10 is about exp(-497000), all of it close to day 10.
    delay = LogNormal(1000, 1)
    d = double_interval_censored(delay, DAY; upper = 10)
    draws = [rand(Xoshiro(i), d) for i in 1:2000]
    @test follows_cdf(d, draws)
    @test cdf(d, 10) == 1
    d = daily(delay; upper = 10)
    @test rand(Xoshiro(1), d) == 9
    @test logpdf(d, 9) ≈ 0 atol = 1.0e-9
    @test -Inf < logpdf(d, 6) < logpdf(d, 7) < -200
    @test logpdf(d, [6, 7]) ≈ logpdf.(d, [6, 7])
end

@testitem "A NaN mass is passed on rather than scored as impossible" begin
    using Distributions, Random

    pe = Uniform(0, 1)
    delay = Gamma(NaN, 1.0; check_args = false)
    ys = [6.0, 7.0]
    for interval in (nothing, 1), upper in (nothing, 10)
        d = double_interval_censored(delay, pe; upper, interval)
        @test isnan(logpdf(d, 7.0))
        @test isnan(pdf(d, 7.0))
        @test isnan(logpdf(PrimaryConditional(d, 0.5), 7.0))
        @test isnan(logpdf(PrimaryConditional(d, [0.2, 0.8]), ys))
        @test isnan(logpdf(latent(d), [0.5, 7.0]))
        if interval !== nothing
            @test all(isnan, logpdf(d, ys))
            @test all(isnan, pdf(d, ys))
        end
    end
    d = double_interval_censored(delay, pe; upper = 10)
    @test_throws ArgumentError rand(Xoshiro(1), d)
end

@testitem "truncated days are exact far into the tail" setup = [
    CensoringSetup,
] begin
    θ = big(3) / 2
    delay = Gamma(2.0, 1.5)
    delay_sf(x) = (1 + x / θ) * exp(-x / θ)
    density(x) = delay_sf(big(x) - 1) - delay_sf(big(x))
    for lower in (2, 40, 60, 100, 900), upper in (nothing, lower + 7)
        top = upper === nothing ? 0 : gamma_day_sf(upper)
        kept = gamma_day_sf(lower) - top
        y = lower + 2
        d = double_interval_censored(delay, DAY; lower, upper)
        @test logpdf(d, y) ≈ log(density(y) / kept) rtol = 1.0e-9
        d = daily(delay; lower, upper)
        mass = log((gamma_day_sf(y) - gamma_day_sf(y + 1)) / kept)
        below = 1 - (gamma_day_sf(y + 1) - top) / kept
        for (f, exact) in ((logpdf, mass), (cdf, below))
            @test f(d, y) ≈ exact rtol = 1.0e-7
            @test only(f(d, [y])) ≈ exact rtol = 1.0e-7
        end
    end

    # Just below an upper bound, where little of the kept mass is left.
    bounds = ((nothing, 40), (nothing, 60), (2, 60), (40, 60), (60, 100))
    for (lower, upper) in bounds
        d = daily(delay; lower, upper)
        top = gamma_day_sf(upper)
        bottom = lower === nothing ? big(1) : gamma_day_sf(lower)
        for x in (upper - 2, upper - 5, upper - 15)
            # The day before `x` ends at `x`.
            above = log((gamma_day_sf(x) - top) / (bottom - top))
            below = log((bottom - gamma_day_sf(x)) / (bottom - top))
            @test logccdf(d, x - 1) ≈ above rtol = 1.0e-10
            @test logcdf(d, x - 1) ≈ below atol = 1.0e-10
        end
    end
end

@testitem "Log densities of delays out to 200 days match exact values" begin
    using Distributions

    # Closed forms for `LogNormal(1.5, 0.5)` with a uniform day, evaluated with
    # 300 bits.
    days = [1, 5, 10, 20, 40, 60, 100, 150, 200]
    continuous = [
        -6.607726221510349, -1.7340116320990024, -3.598569817130559,
        -7.514942056072628, -13.371994398639567, -17.68471400220044,
        -24.047108579521296, -29.834902093454538, -34.33773010016136,
    ]
    daily = [
        -3.9873439554669083, -1.861258657227099, -3.8017547811131482,
        -7.685173949494457, -13.49180077239025, -17.778216202361108,
        -24.113545878125812, -29.884668032770136, -34.377966662384594,
    ]
    law = LogNormal(1.5, 0.5)
    d = primary_censored(law, Uniform(0, 1))
    @test all(isapprox.(logpdf.(d, days), continuous; rtol = 1.0e-13))
    d = double_interval_censored(law, Uniform(0, 1); interval = 1)
    @test all(isapprox.(logpdf.(d, days), daily; rtol = 1.0e-11))
    @test all(isapprox.(logpdf(d, days), daily; rtol = 1.0e-11))
    @test pdf(d, days) ≈ exp.(daily) atol = 1.0e-12

    # Very narrow delays far out, by the same route.
    narrow = ((Gamma(1.0e4, 1.0e-3), 14), (Gamma(1.0e5, 1.0e-4), 12))
    for ((law, day), exact) in zip(narrow, (-386.1228993516, -480.1704698869))
        d = double_interval_censored(law, Uniform(0, 1); interval = 1)
        @test logpdf(d, day) ≈ exact rtol = 1.0e-8
    end
end

@testitem "Daily masses of a delay with a very large mean" begin
    using Distributions, QuadGK

    # The mean is so large that a difference of partial means loses its digits.
    laws = (
        (LogNormal(1.5, σ) for σ in (5, 7, 8, 9, 10, 12, 40, 89))...,
        (Weibull(k, 2.0) for k in (0.01, 0.03, 0.05, 0.08))...,
    )
    days = [1, 2, 5, 10, 20]
    rtol = 1.0e-12
    for law in laws
        d = double_interval_censored(law, Uniform(0, 1); interval = 1)
        # The density weighted by the overlap of a day with the uniform window.
        exact = map(days) do y
            up = quadgk(t -> pdf(law, t) * (t - y + 1), y - 1, y; rtol)
            down = quadgk(t -> pdf(law, t) * (y + 1 - t), y, y + 1; rtol)
            return first(up) + first(down)
        end
        @test all(isapprox.(pdf.(d, days), exact; rtol = 1.0e-8))
        @test all(isapprox.(pdf(d, days), exact; rtol = 1.0e-8))
    end
end

@testitem "BigFloat parameters give the Float64 scores" setup = [
    CensoringSetup,
] begin
    d = daily()
    wide = daily(LogNormal(big(1.5), big(0.75)), Uniform(big(0), big(1)))
    ys = [1.0, 3.0]
    for f in (pdf, logpdf, cdf)
        @test f(wide, 3.0) isa BigFloat
        @test f(wide, 3.0) ≈ f(d, 3.0) rtol = 1.0e-8
    end
    @test logpdf(wide, ys) ≈ logpdf(d, ys) rtol = 1.0e-8
    @test cdf(wide, ys) ≈ cdf(d, ys) rtol = 1.0e-8
    for p in (0.5, [0.5, 0.2])
        y = p isa Real ? 3.0 : ys
        @test logpdf(PrimaryConditional(wide, p), y) ≈
            logpdf(PrimaryConditional(d, p), y) rtol = 1.0e-8
    end
end
