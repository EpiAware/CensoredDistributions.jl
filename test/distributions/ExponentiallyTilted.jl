@testitem "ExponentiallyTilted checks and reports its parameters" begin
    using Distributions

    d = ExponentiallyTilted(-2.0, 3.0, 1.2)
    @test params(d) == (-2.0, 3.0, 1.2)
    @test extrema(d) == (-2.0, 3.0)
    for (x, inside) in (-2.1 => false, -2.0 => true, 3.0 => true, 3.1 => false)
        @test insupport(d, x) == inside
    end
    @test params(ExponentiallyTilted(0, 1.0, 2)) === (0.0, 1.0, 2.0)

    bad = (
        (1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (Inf, 1.0, 1.0), (0.0, Inf, 1.0),
        (0.0, 1.0, Inf), (0.0, 1.0, NaN),
    )
    for args in bad
        @test_throws ArgumentError ExponentiallyTilted(args...)
    end
end

@testitem "ExponentiallyTilted matches its formulas at every tilt" begin
    using Distributions

    # The defining formulas in 400-bit arithmetic, where they do not cancel.
    tilts = (
        1.0e-15, 1.0e-12, 1.0e-8, 0.04, 0.06, 0.3, 14.0, 16.0, 400.0,
        -1.0e-8, -0.3, -20.0, -400.0,
    )
    setprecision(BigFloat, 400) do
        for r in tilts, (lo, hi) in ((1.0, 3.0), (-3.0, -1.0), (0.5, 0.75))
            d = ExponentiallyTilted(lo, hi, r)
            width = big(hi) - lo
            z = width * r
            for share in (0.001, 0.3, 0.9)
                x = lo + share * (hi - lo)
                y = big(x) - lo
                density = big(r) * exp(r * y) / expm1(z)
                @test pdf(d, x) ≈ Float64(density)
                @test logpdf(d, x) ≈ log(density) atol = 1.0e-12
                below = expm1(r * y) / expm1(z)
                @test cdf(d, x) ≈ below atol = 1.0e-12
                @test logcdf(d, x) ≈ log(below) atol = 1.0e-12
            end
            exact_quantile(p) = lo + log1p(p * expm1(z)) / r
            for p in (0.01, 0.5, 0.99)
                @test quantile(d, p) ≈ exact_quantile(p) atol = 1.0e-12
            end
            @test median(d) ≈ exact_quantile(big(0.5)) atol = 1.0e-12
            @test mean(d) ≈ lo + width * (1 / (1 - exp(-z)) - 1 / z)
            variance = width^2 * (1 / z^2 - 1 / (4 * sinh(z / 2)^2))
            @test var(d) ≈ variance
            @test std(d) ≈ sqrt(variance)
        end
    end
end

@testitem "ExponentiallyTilted with no tilt is uniform" begin
    using Distributions

    d = ExponentiallyTilted(0.0, 2.0, 0.0)
    uniform = Uniform(0.0, 2.0)
    for f in (pdf, logpdf, cdf, logcdf), x in (-0.1, 0.0, 0.2, 1.8, 2.0, 2.1)
        @test f(d, x) ≈ f(uniform, x)
    end
    for p in (0.0, 0.1, 0.5, 0.9, 1.0)
        @test quantile(d, p) == quantile(uniform, p)
    end
    for f in (mean, var, std, median)
        @test f(d) == f(uniform)
    end
end

@testitem "ExponentiallyTilted outside and at the ends of its support" begin
    using Distributions

    for r in (-2.0, 1.5)
        d = ExponentiallyTilted(0.0, 1.0, r)
        for x in (-0.1, 1.1)
            @test pdf(d, x) == 0
            @test logpdf(d, x) == -Inf
        end
        @test cdf.(d, [-0.1, 0.0, 1.0, 1.1]) == [0, 0, 1, 1]
        @test logcdf.(d, [-0.1, 0.0, 1.0, 1.1]) == [-Inf, -Inf, 0, 0]
        for p in (-0.1, 1.1)
            @test_throws ArgumentError quantile(d, p)
        end
    end
end

@testitem "ExponentiallyTilted draws follow its cdf" setup = [
    CensoringSetup,
] begin
    for (lo, hi) in ((0.0, 1.0), (2.0, 5.0), (-3.0, -1.0)),
            r in (0.0, 1.0e-12, 0.8, 5.0, -0.5, -5.0)

        d = ExponentiallyTilted(lo, hi, r)
        @test follows_cdf(d, rand(Xoshiro(1), d, 5_000))
    end
end

@testitem "ExponentiallyTilted quantiles stay inside the support" begin
    using Distributions, Random

    for T in (Float64, Float32), r in (-800, -40, 0, 20, 40, 110, 800)
        d = ExponentiallyTilted(T(1), T(3), T(r))
        @test quantile(d, zero(T)) == minimum(d)
        @test quantile(d, one(T)) == maximum(d)
        @test all(x -> insupport(d, x), rand(Xoshiro(1), d, 10_000))
    end
end

@testitem "ExponentiallyTilted keeps its number type" begin
    using Distributions, Random

    d = ExponentiallyTilted(0.0f0, 1.0f0, 0.5f0)
    for f in (pdf, logpdf, cdf, logcdf), x in (-1.0f0, 0.1f0, 0.3f0, 2.0f0)
        @test f(d, x) isa Float32
    end
    @test quantile(d, 0.5f0) isa Float32
    @test rand(Xoshiro(1), d) isa Float32
    # Integer parameters still draw real numbers.
    @test rand(Xoshiro(1), ExponentiallyTilted(0, 1, 2), 3) isa Vector{Float64}
end
