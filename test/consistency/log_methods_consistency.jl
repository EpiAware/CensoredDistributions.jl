@testitem "log methods agree with the plain ones" setup = [
    CensoringSetup, CensoredLaws,
] begin
    for d in CENSORED_LAWS, x in grid(d)
        @test exp(logpdf(d, x)) ≈ pdf(d, x) atol = 1.0e-12
        @test exp(logcdf(d, x)) ≈ cdf(d, x) atol = 1.0e-12
        @test exp(logccdf(d, x)) ≈ ccdf(d, x) atol = 1.0e-12
        @test cdf(d, x) + ccdf(d, x) ≈ 1 atol = 1.0e-10
        insupport(d, x) || @test logpdf(d, x) == -Inf
    end
end

@testitem "logcdf rises and logccdf falls" setup = [
    CensoringSetup, CensoredLaws,
] begin
    # Near log(1) = 0 the values can wobble by rounding.
    rises(v) = all(v[i + 1] >= v[i] - 1.0e-12 for i in 1:(length(v) - 1))
    for d in CENSORED_LAWS
        @test rises(logcdf.(d, grid(d)))
        @test rises(reverse(logccdf.(d, grid(d))))
    end
end

@testitem "log methods reach their limits" setup = [
    CensoringSetup, CensoredLaws,
] begin
    for d in CENSORED_LAWS
        # The tails of `Cauchy` and of `LogNormal(10, 5)` are the heaviest.
        @test logpdf(d, -1.0e10) < -40
        @test logpdf(d, -Inf) == -Inf
        @test isequal(logpdf(d, NaN), NaN) || logpdf(d, NaN) == -Inf
        @test logcdf(d, -1.0e10) < -20
        @test logcdf(d, 1.0e10) ≈ 0 atol = 5.0e-3
        @test logcdf(d, -Inf) == -Inf
        @test logcdf(d, Inf) == 0
        @test logccdf(d, -1.0e10) ≈ 0 atol = 1.0e-8
        @test logccdf(d, 1.0e10) < -5
    end
end

@testitem "quantiles invert the cdf" setup = [
    CensoringSetup, CensoredLaws,
] begin
    for d in CENSORED_LAWS
        @test quantile(d, 0.0) ≈ minimum(d) atol = 1.0e-3
        @test quantile(d, 1.0) ≈ maximum(d) atol = 1.0e-1
        # Distributions does not check the level for a truncated law.
        if !(d isa Truncated)
            @test_throws ArgumentError quantile(d, -0.1)
            @test_throws ArgumentError quantile(d, 1.1)
        end
        for p in (0.05, 0.3, 0.5, 0.7, 0.95)
            q = quantile(d, p)
            if Distributions.value_support(typeof(d)) === Continuous
                @test cdf(d, q) ≈ p atol = 1.0e-3
            else
                @test_throws ArgumentError quantile(d, NaN)
                # The start of the first interval whose cdf reaches `p`.
                @test insupport(d, q) && pdf(d, q) > 0
                @test cdf(d, q - 1.0e-6) <= p <= cdf(d, q)
            end
        end
    end
end

@testitem "draws follow the cdf" setup = [CensoringSetup, CensoredLaws] begin
    for d in CENSORED_LAWS
        draws = rand(Xoshiro(1), d, 5_000)
        @test all(x -> insupport(d, x), draws)
        @test follows_cdf(d, draws)
    end
end

@testitem "a vector of days scores like its values" setup = [
    CensoringSetup, CensoredLaws,
] begin
    using CensoredDistributions: IntervalCensored

    for d in CENSORED_LAWS
        d isa IntervalCensored || continue
        xs = repeat(collect(grid(d)), 2)
        for f in (pdf, logpdf, cdf)
            @test f(d, xs) ≈ f.(d, xs)
        end
    end
end

@testitem "log methods stay finite for extreme parameters" begin
    using Distributions

    laws = [
        interval_censored(Normal(0, 1.0e-10), 1.0e-12),
        interval_censored(Normal(0, 1), 1.0e-10),
        interval_censored(Normal(0, 1), 1.0e10),
        interval_censored(Normal(1.0e6, 1.0e-6), 2.0),
        primary_censored(Exponential(1.0e8), Uniform(0, 1.0e-10)),
        interval_censored(Normal(0, 1.0e6), 1.0e3),
        primary_censored(Gamma(0.1, 1.0e4), Uniform(0, 1.0e2)),
        double_interval_censored(
            Gamma(0.5, 2.0e7), Uniform(0, 1.0e6); lower = 1.0e7, upper = 1.0e9,
            interval = 1.0e5
        ),
        double_interval_censored(
            truncated(Exponential(1.0e-10), 0.0, 2.0e-10), Uniform(0, 1.0e-12);
            interval = 1.0e-15
        ),
    ]
    for d in laws
        x = quantile(d, 0.4)
        @test -Inf < logcdf(d, x) <= 0
        @test isfinite(logpdf(d, x))
        @test logccdf(d, x) <= 0
    end
    # All the mass is in the first of these very wide intervals.
    d = double_interval_censored(
        Exponential(1.0e-3), Uniform(0, 1.0e-6); interval = 1.0e4
    )
    @test logpdf(d, 0.0) ≈ 0 atol = 1.0e-12
    # The survival there is `exp(-1.0e6 / 1.0e-3)`.
    @test logpdf(d, 1.0e6) ≈ -1.0e9
end
