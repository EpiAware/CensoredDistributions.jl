@testitem "primary_censored holds its delay, primary event and solver" setup = [
    CensoringSetup,
] begin
    using CensoredDistributions: PrimaryCensored, solver_method
    using ConvolvedDistributions: AnalyticalSolver, GaussLegendre, NumericSolver
    using Integrals

    primary = Uniform(1.0, 2.0)
    default = primary_censored(DELAY, primary)
    @test default isa PrimaryCensored
    @test default.dist === DELAY
    @test default.primary_event === primary
    @test params(default) == (1.5, 0.75, 1.0, 2.0)
    # Both ways to build the law have the same default, and an explicit solver
    # is kept as given.
    @test solver_method(default) === AnalyticalSolver()
    @test solver_method(PrimaryCensored(DELAY, primary)) ===
        solver_method(default)
    for method in (AnalyticalSolver(), NumericSolver(GaussLegendre(; n = 32)))
        @test solver_method(primary_censored(DELAY, primary; method)) === method
    end

    # An algorithm from Integrals.jl works as the payload too.
    window = truncated(Normal(0.5, 0.3), 0.0, 1.0)
    reference = cdf(primary_censored(DELAY, window), 2.0)
    for S in (AnalyticalSolver, NumericSolver),
            payload in (QuadGKJL(), HCubatureJL())

        d = primary_censored(DELAY, window; method = S(payload))
        @test solver_method(d) isa S
        @test solver_method(d).solver === payload
        @test cdf(d, 2.0) ≈ reference atol = 1.0e-6
    end

    # The primary event is always given, by position.
    for f in (primary_censored, double_interval_censored)
        @test_throws "second argument" f(DELAY)
        @test_throws "second argument" f(DELAY; primary_event = primary)
        @test_throws "is the number 1" f(DELAY, 1)
        @test_throws "with a dot after its name" f([DELAY, DELAY], primary)
    end
    @test_throws ArgumentError primary_censored(
        DELAY, primary; method = :numeric
    )
end

@testitem "A mixture delay is the mixture of its censored components" begin
    using ConvolvedDistributions: ExponentiallyTilted
    using Distributions

    # Two narrow peaks seven days apart, inside a window of seven days. The
    # share of each peak that has passed is linear in time.
    narrow = MixtureModel([Normal(2, 0.01), Normal(8, 0.01)], [0.3, 0.7])
    d = primary_censored(narrow, Uniform(0, 7))
    for x in (3.0, 5.0, 8.5, 12.0)
        share = 0.3 * min(x - 2, 7) / 7 + 0.7 * clamp(x - 8, 0, 7) / 7
        @test cdf(d, x) ≈ share
        @test ccdf(d, x) ≈ 1 - share
        @test logcdf(d, x) ≈ log(share)
        @test logccdf(d, x) ≈ log1p(-share)
    end
    @test pdf(d, 5.0) ≈ 0.3 / 7
    @test logpdf(d, 12.0) ≈ log(0.7 / 7)
    @test sum(pdf(interval_censored(d, 1), 0:30)) ≈ 1
    for p in (0.1, 0.5, 0.9)
        @test cdf(d, quantile(d, p)) ≈ p
    end

    # Components of different families, one with no weight.
    parts = (Gamma(2.0, 1.5), LogNormal(1.5, 0.5), Weibull(2.0, 3.0))
    weights = [0.4, 0.6, 0.0]
    primary = ExponentiallyTilted(0.0, 1.0, 0.3)
    d = primary_censored(MixtureModel([parts...], weights), primary)
    censored_parts = [primary_censored(part, primary) for part in parts]
    for f in (cdf, ccdf, pdf), x in (0.5, 3.0, 12.0, 60.0)
        @test f(d, x) ≈ sum(weights .* f.(censored_parts, x))
    end
    @test logccdf(d, 60.0) ≈ log(ccdf(d, 60.0))
    daily = double_interval_censored(
        MixtureModel([parts...], weights), primary; upper = 20, interval = 1
    )
    @test pdf(daily, collect(0.0:19)) ≈ pdf.(daily, 0:19)
    @test sum(pdf(daily, 0:19)) ≈ 1
end

@testitem "A delay with mass on its bounds keeps that mass" setup = [
    CensoringSetup,
] begin
    delay = LogNormal()
    for bounds in ((; upper = 3), (; lower = 0.5), (; lower = 0.5, upper = 3))
        law = censored(delay; bounds...)
        d = primary_censored(law, DAY)
        for x in (0.7, 2.0, 3.5, 4.0)
            exact = average_over(
                p -> cdf(law, x - p), DAY; breaks = (x - 3, x - 0.5)
            )
            @test cdf(d, x) ≈ exact atol = 1.0e-10
        end
        @test sum(pdf(daily(law), 0:400)) ≈ 1 atol = 1.0e-8
    end
end

@testitem "A law truncated far in the tail keeps its cdf and survival" begin
    using Distributions

    # `Exponential(1)` plus a uniform day has survival `c * exp(-x)` past one
    # day, so the constant cancels from every share of the kept mass.
    law = primary_censored(Exponential(1.0), Uniform(0, 1))
    for lower in (2, 40, 300), upper in (nothing, lower + 5)
        d = truncated(law; lower, upper)
        beyond = upper === nothing ? 0.0 : exp(-5)
        for x in lower .+ (0.5, 2.0, 4.0)
            above = (exp(lower - x) - beyond) / (1 - beyond)
            @test ccdf(d, x) ≈ above rtol = 1.0e-9
            @test logccdf(d, x) ≈ log(above) rtol = 1.0e-9
            @test cdf(d, x) ≈ 1 - above rtol = 1.0e-9
            @test logcdf(d, x) ≈ log1p(-above) rtol = 1.0e-9
        end
        @test cdf(d, lower - 1) == 0
        @test logcdf(d, lower - 1) == -Inf
        @test ccdf(d, lower) == 1
        @test logccdf(d, lower) == 0
        top = upper === nothing ? Inf : upper
        @test cdf(d, top) == 1
        @test logcdf(d, top) == 0
        @test ccdf(d, top) == 0
        @test logccdf(d, top) == -Inf
    end
end

@testitem "Truncation bounds must be in order" begin
    using Distributions

    law = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
    @test_throws ArgumentError truncated(law, 30.0, 20.0)
    @test_throws ArgumentError truncated(law; lower = 30, upper = 20)
    @test_throws ArgumentError double_interval_censored(
        LogNormal(1.5, 0.75), Uniform(0, 1);
        lower = 30, upper = 20, interval = 1
    )
end

@testitem "Draws from a law truncated to very little mass" begin
    using Distributions, Random

    # The share of the kept mass above each draw is uniform. `1.63 / √n` is the
    # 1% critical value of the Kolmogorov-Smirnov statistic.
    n = 2000
    function uniform_shares(shares)
        gaps = sort(shares) .- (1:n) ./ n
        return maximum(abs, gaps) < 1.63 / sqrt(n)
    end
    for delay in (LogNormal(1.5, 0.5), Gamma(2.0, 3.0), Weibull(1.0, 5.0)),
            (lower, upper) in ((90, nothing), (90, 92), (300, nothing))

        law = primary_censored(delay, Uniform(0, 1))
        d = truncated(law; lower, upper)
        draws = rand(Xoshiro(1), d, n)
        @test all(x -> insupport(d, x), draws)
        beyond = upper === nothing ? big(0) : exp(big(logccdf(law, upper)))
        above = [exp(big(logccdf(law, x))) - beyond for x in draws]
        @test uniform_shares(above ./ exp(big(d.logtp)))
    end

    law = primary_censored(LogNormal(1.5, 0.5), Uniform(0, 1))
    d = truncated(law; upper = 0.3)
    draws = rand(Xoshiro(1), d, n)
    @test all(x -> insupport(d, x), draws)
    @test uniform_shares(cdf.(d, draws))
end

@testitem "a uniform day on an exponential delay has a known cdf" setup = [
    CensoringSetup,
] begin
    d = primary_censored(Exponential(1.0), DAY)
    @test cdf(d, 0) == 0
    for x in 1:10
        @test cdf(d, x) ≈ 1 - (exp(1) - 1) * exp(-x)
        @test pdf(d, x) ≈ (exp(1) - 1) * exp(-x)
    end
    # A very small survival is kept rather than rounded to zero.
    @test 0 < ccdf(primary_censored(LogNormal(3.5, 1.5), DAY), 1.0e8) < 1.0e-20
end

@testitem "PrimaryCensored support includes primary_event bounds" begin
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver
    using Distributions

    d = primary_censored(Uniform(0.0, 1.0), Uniform(2.0, 5.0))
    @test minimum(d) == 2.0
    @test maximum(d) == 6.0
    @test !insupport(d, 0.5)
    @test insupport(d, 2.0)
    @test insupport(d, 5.5)
    @test insupport(d, 6.0)
    @test !insupport(d, 6.5)
    @test cdf(d, minimum(d)) == 0.0
    @test cdf(d, maximum(d)) ≈ 1.0
    @test isfinite(logpdf(d, 5.5))
    @test logpdf(d, 0.5) == -Inf

    ic = interval_censored(d, 1.0)
    @test minimum(ic) == 2.0
    @test maximum(ic) == 6.0
    @test insupport(ic, 5.5)
    @test !insupport(ic, 0.5)

    for solver in (AnalyticalSolver(), NumericSolver())
        d_neg = primary_censored(
            Gamma(2.0, 1.0), Uniform(-2.0, 0.0); method = solver
        )
        @test minimum(d_neg) == -2.0
        @test maximum(d_neg) == Inf
        @test !insupport(d_neg, -2.5)
        @test insupport(d_neg, -1.0)
        @test cdf(d_neg, -2.0) == 0.0
        @test cdf(d_neg, -1.0) > 0.0
        @test logcdf(d_neg, -2.0) == -Inf
        @test isfinite(logcdf(d_neg, -1.0))
    end
end

@testitem "PrimaryCensored daily masses are consistent with support" begin
    using Distributions

    L = 16
    d = primary_censored(Gamma(2.0, 3.0), Uniform(0.0, 1.0))
    raw = [cdf(d, k) - cdf(d, k - 1) for k in 1:L]
    d_trunc = truncated(d; upper = L)
    trunc_masses = [cdf(d_trunc, k) - cdf(d_trunc, k - 1) for k in 1:L]
    @test maximum(d_trunc) == L
    @test sum(trunc_masses) ≈ 1.0 atol = 1.0e-12
    @test trunc_masses ≈ raw ./ cdf(d, L) atol = 1.0e-12

    # A bounded delay extends past its own maximum by the primary window, so
    # the final daily bin keeps only the mass not already counted below it.
    d_bounded = primary_censored(
        truncated(Gamma(2.0, 3.0); upper = L), Uniform(0.0, 1.0)
    )
    @test maximum(d_bounded) == L + 1
    masses = [cdf(d_bounded, k) - cdf(d_bounded, k - 1) for k in 1:(L + 1)]
    @test sum(masses) ≈ 1.0 atol = 1.0e-12
    @test masses[end] ≈ 1 - cdf(d_bounded, L) atol = 1.0e-12
    @test cdf(d_bounded, L) < 1
end

@testitem "PrimaryCensored moments match its density" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: cumulants

    # Each law, with the kinks of its density.
    laws = (
        (primary_censored(Gamma(2.0, 1.5), DAY), (0, 1, Inf)),
        (primary_censored(Weibull(2.0, 1.5), Uniform(-2, 0)), (-2, 0, Inf)),
        (primary_censored(Uniform(0, 1), Uniform(2, 5)), (2, 3, 5, 6)),
    )
    for (d, breaks) in laws
        moment(k) = first(quadgk(x -> x^k * pdf(d, x), breaks...))
        @test mean(d) ≈ moment(1)
        @test var(d) ≈ moment(2) - moment(1)^2
        @test std(d) ≈ sqrt(var(d))
        scaled(k) = first(
            quadgk(x -> ((x - mean(d)) / std(d))^k * pdf(d, x), breaks...)
        )
        @test skewness(d) ≈ scaled(3) atol = 1.0e-7
        @test kurtosis(d) ≈ scaled(4) - 3 atol = 1.0e-7
        @test cumulants(d)[3] ≈ skewness(d) * std(d)^3
    end
end

@testitem "A vector scores exactly as its values do one at a time" begin
    using ConvolvedDistributions: ExponentiallyTilted
    using Distributions

    delays = (
        Gamma(2.0, 2.0), LogNormal(1.5, 0.5), Weibull(2.0, 5.0),
        truncated(Gamma(2.0, 2.0); upper = 9),
    )
    values = (
        collect(0.0:20.0), 0:5, Real[0, 1.0, 2.5f0, 30], [-1.0, NaN, Inf],
        Float64[],
    )
    primaries = (Uniform(0, 1), ExponentiallyTilted(0.0, 1.0, 0.3))
    for delay in delays, primary in primaries
        d = primary_censored(delay, primary)
        for f in (pdf, logpdf, cdf, logcdf, ccdf, logccdf), x in values
            @test isequal(f(d, x), [f(d, xi) for xi in x])
        end
    end
end

@testitem "cdf ends have the number type of the values between them" begin
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver
    using Distributions

    for method in (AnalyticalSolver(), NumericSolver())
        d = primary_censored(
            Gamma(2.0f0, 1.5f0), Uniform(1.0f0, 2.0f0); method
        )
        for (f, below, above) in ((cdf, 0, 1), (logcdf, -Inf, 0))
            T = typeof(f(d, 2.5f0))
            for (x, exact) in ((0.5f0, below), (Inf32, above))
                value = @inferred(f(d, x))
                @test value isa T
                @test value == exact
            end
        end
    end
end

@testitem "Censored distributions preserve Float32" begin
    using Distributions

    pe = Uniform(0.0f0, 1.0f0)
    for delay in (Gamma(2.0f0, 1.5f0), LogNormal(1.5f0, 0.75f0))
        d = primary_censored(delay, pe)
        for f in (cdf, logcdf, pdf, logpdf)
            @test f(d, 2.5f0) isa Float32
        end
    end
    ic = interval_censored(Gamma(2.0f0, 1.5f0), 1.0f0)
    @test cdf(ic, 2.5f0) isa Float32
    @test pdf(ic, 2.0f0) isa Float32
    @test logpdf(ic, 2.0f0) isa Float32
    dic = double_interval_censored(
        Gamma(2.0f0, 1.5f0), pe; upper = 10.0f0, interval = 1.0f0
    )
    @test pdf(dic, 2.0f0) isa Float32
    @test logpdf(dic, 2.0f0) isa Float32
end

@testitem "Default numeric quadrature matches an adaptive reference" begin
    using ConvolvedDistributions: AnalyticalSolver, ExponentiallyTilted,
        NumericSolver
    using Distributions
    using QuadGK: quadgk

    # The default against an adaptive reference
    # P(X + P <= x) = ∫ F_X(x - u) f_P(u) du, including a heavy tail and a
    # primary event with unbounded support.
    cases = [
        (LogNormal(0.0, 1.5), Gamma(2.0, 1.0), (1.0, 4.0, 20.0)),
        (Weibull(1.5, 2.0), Normal(1.0, 0.5), (1.0, 3.0, 8.0)),
        (LogNormal(1.5, 0.75), Gamma(2.0, 1.0), (2.0, 6.0, 15.0)),
        (Gamma(2.0, 1.0), Uniform(0.0, 1.0), (0.5, 3.0, 9.0)),
        (LogNormal(1.5, 0.75), Uniform(0.5, 3.5), (1.0, 6.0, 20.0)),
        (Weibull(1.7, 2.0), Uniform(0.5, 3.5), (1.0, 3.0, 8.0)),
        (Exponential(1.5), Uniform(0.0, 1.0), (0.5, 3.0, 9.0)),
        (Normal(4.0, 1.0), Uniform(0.0, 1.0), (1.0, 4.0, 8.0)),
        (Gamma(2.0, 1.5), ExponentiallyTilted(0.0, 1.0, 0.5), (0.5, 3.0, 9.0)),
        (Cauchy(0.0, 1.0), truncated(Normal(0, 2), -5, 5), (-4.0, 0.0, 6.0)),
    ]
    for (delay, pe, xs) in cases
        for method in (AnalyticalSolver(), NumericSolver())
            d = primary_censored(delay, pe; method = method)
            for x in xs
                # Split at the point where the delay reaches zero.
                lo, hi = minimum(pe), maximum(pe)
                nodes = lo < x < hi ? (lo, x, hi) : (lo, hi)
                average(f) = first(
                    quadgk(
                        u -> f(delay, x - u) * pdf(pe, u), nodes...;
                        rtol = 1.0e-12,
                    )
                )
                @test cdf(d, x) ≈ average(cdf) atol = 1.0e-6
                @test ccdf(d, x) ≈ average(ccdf) atol = 1.0e-6
                @test pdf(d, x) ≈ average(pdf) atol = 1.0e-6
                @test cdf(d, quantile(d, cdf(d, x))) ≈ cdf(d, x)
            end
        end
    end
end

@testitem "Masses of narrow and wide delays match the tails at both ends" begin
    using Distributions
    using ConvolvedDistributions: ExponentiallyTilted, logmass, mass

    # From a spread of 0.3% of the mean to three times it, with intervals that
    # start far down one tail and end in the other.
    laws(m, c) = (
        Gamma(1 / c^2, m * c^2), truncated(Gamma(1 / c^2, m * c^2); upper = 6),
        LogNormal(log(m), c), Weibull(1.1 / c, m), Normal(m, m * c),
        InverseGamma(2 + 1 / c^2, m * (1 + 1 / c^2)),
    )
    events = (
        Uniform(0, 1), Uniform(0, 7), Uniform(2, 2.5),
        ExponentiallyTilted(0.0, 1.0, 1.2),
    )
    levels = (1.0e-10, 0.01, 0.5, 0.99, 1 - 1.0e-10)
    wrong = String[]
    for m in (1.0, 5.0), c in (0.003, 0.01, 0.03, 0.1, 0.3, 3.0),
            law in laws(m, c), event in events

        d = primary_censored(law, event)
        starts = [quantile(law, level) for level in levels]
        for a in [starts; starts .- maximum(event); starts .+ 1; 0.05],
                width in (0.1, 1.0, 7.0)

            b = a + width
            share = cdf(d, b) < 0.5 ? cdf(d, b) - cdf(d, a) :
                ccdf(d, a) - ccdf(d, b)
            got = mass(d, a, b)
            right = isapprox(got, share; atol = 1.0e-6) && 0 <= got <= 1 &&
                logmass(d, a, b) <= 0
            right || push!(wrong, "$law, $event, $a to $b: $got, not $share")
        end
    end
    @test wrong == String[]
end

@testitem "Quantiles of truncated delays are right in both tails" setup = [
    CensoringSetup,
] begin
    # Past a bound far in its tail an exponential delay starts again.
    far = truncated(primary_censored(Exponential(1.0), DAY); lower = 40)
    for p in (0.001, 0.5, 0.999)
        @test quantile(far, p) ≈ 40 - log1p(-p)
    end
    @test (quantile(far, 0), quantile(far, 1)) == (40, Inf)
    @test_throws ArgumentError quantile(far, 1.5)

    for (lower, upper) in ((nothing, 9), (1, 9), (4, nothing), (30, 32))
        d = truncated(primary_censored(Gamma(2.0, 1.5), DAY), lower, upper)
        for p in (1.0e-6, 0.1, 0.5, 0.9, 1 - 1.0e-6)
            @test cdf(d, quantile(d, p)) ≈ p atol = 1.0e-10
        end
    end
end
