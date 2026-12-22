@testsnippet CensoredLaws begin
    using Distributions

    const CENSORED_LAWS = [
        primary_censored(Gamma(2.0, 1.5), Uniform(0, 1)),
        primary_censored(LogNormal(1.0, 0.5), Uniform(0.5, 1.5)),
        primary_censored(Exponential(2.0), Uniform(0, 2)),
        primary_censored(Weibull(1.5, 2.0), Uniform(0, 0.5)),
        interval_censored(Normal(5, 2), 1.0),
        interval_censored(Gamma(3, 1), 0.5),
        interval_censored(LogNormal(1, 0.5), 0.25),
        interval_censored(Exponential(1), 2.0),
        interval_censored(Normal(0, 1), [0.0, 2.0, 5.0]),
        interval_censored(Gamma(2, 1), [0.0, 1.0, 3.0, 6.0]),
        interval_censored(Exponential(0.5), [-1.0, 1.0, 4.0]),
        interval_censored(truncated(Normal(0, 1), -3, 3), [-2.0, 0.0, 2.0]),
        double_interval_censored(LogNormal(1, 0.5), Uniform(0, 1); upper = 10),
        double_interval_censored(Exponential(1), Uniform(0, 1); interval = 0.5),
        double_interval_censored(
            Weibull(2, 1), Uniform(0, 0.5);
            lower = 1.0, upper = 8.0, interval = 0.25
        ),
    ]

    # A grid over the bulk of the support, past both of its ends.
    function grid(d)
        lo = isfinite(minimum(d)) ? minimum(d) - 1.0 : -6.0
        hi = isfinite(maximum(d)) ? maximum(d) + 1.0 : 12.0
        return range(lo, hi; length = 41)
    end
end

@testitem "log methods agree with the plain ones" setup = [CensoredLaws] begin
    for d in CENSORED_LAWS, x in grid(d)
        @test exp(logpdf(d, x)) ≈ pdf(d, x) atol = 1.0e-12
        @test exp(logcdf(d, x)) ≈ cdf(d, x) atol = 1.0e-12
        @test exp(logccdf(d, x)) ≈ ccdf(d, x) atol = 1.0e-12
        @test cdf(d, x) + ccdf(d, x) ≈ 1 atol = 1.0e-10
        insupport(d, x) || @test logpdf(d, x) == -Inf
    end
end

@testitem "logcdf rises and logccdf falls" setup = [CensoredLaws] begin
    # Near log(1) = 0 the values can wobble by rounding.
    rises(v) = all(v[i + 1] >= v[i] - 1.0e-12 for i in 1:(length(v) - 1))
    for d in CENSORED_LAWS
        @test rises(logcdf.(d, grid(d)))
        @test rises(reverse(logccdf.(d, grid(d))))
    end
end

@testitem "log methods reach their limits" setup = [CensoredLaws] begin
    for d in CENSORED_LAWS
        @test logpdf(d, -1.0e10) == -Inf
        @test logpdf(d, -Inf) == -Inf
        @test logcdf(d, -1.0e10) < -100
        @test logcdf(d, 1.0e10) ≈ 0 atol = 1.0e-8
        @test logccdf(d, -1.0e10) ≈ 0 atol = 1.0e-8
        @test logccdf(d, 1.0e10) < -100
    end
end

@testitem "log methods stay finite for extreme parameters" begin
    using Distributions

    laws = [
        interval_censored(Normal(0, 1.0e-10), 1.0e-12),
        primary_censored(Exponential(1.0e8), Uniform(0, 1.0e-10)),
        interval_censored(Normal(0, 1.0e6), 1.0e3),
        primary_censored(Gamma(0.1, 1.0e4), Uniform(0, 1.0e2)),
        double_interval_censored(
            Gamma(0.5, 2.0e7), Uniform(0, 1.0e6); lower = 1.0e7, upper = 1.0e9,
            interval = 1.0e5
        ),
    ]
    for d in laws
        x = quantile(d, 0.4)
        for f in (logcdf, logccdf)
            @test -Inf < f(d, x) <= 0
        end
        @test isfinite(logpdf(d, x))
    end
end
