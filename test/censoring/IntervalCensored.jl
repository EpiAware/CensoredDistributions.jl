@testitem "interval_censored holds its law and its intervals" setup = [
    CensoringSetup,
] begin
    using CensoredDistributions: interval_width, is_regular_intervals

    law = Normal(5, 2)
    regular = interval_censored(law, 0.5)
    @test params(regular) == (5.0, 2.0, 0.5)
    @test is_regular_intervals(regular)
    @test interval_width(regular) == 0.5

    b = [0.0, 2.0, 5.0, 10.0]
    arbitrary = interval_censored(Gamma(2.0, 1.5), b)
    @test params(arbitrary) == (2.0, 1.5, b)
    @test !is_regular_intervals(arbitrary)
    @test support(arbitrary) == b

    # The support starts and ends at the interval holding each end of the law's.
    bounded = interval_censored(Uniform(0.7, 2.6), 0.5)
    @test extrema(bounded) == (0.5, 2.5)

    for intervals in (0.0, -1.0, [1.0], [2.0, 1.0], [1.0, 1.0, 2.0])
        @test_throws ArgumentError interval_censored(law, intervals)
    end
end

@testitem "the largest value of a law is one that it records" setup = [
    CensoringSetup,
] begin
    delay = Gamma(2.0, 1.5)
    bins = [0, 1, 2, 7, 14]
    cases = (
        daily(delay; upper = 10) => 9, daily(delay; upper = 9.5) => 9,
        interval_censored(truncated(delay; upper = 14), 7) => 7,
        interval_censored(Uniform(0, 3), 1) => 2,
        # 3 * 0.1 is a little more than 0.3.
        interval_censored(Uniform(0, 0.3), 0.1) => 0.2,
        interval_censored(truncated(delay; upper = 7), bins) => 2,
        interval_censored(truncated(delay; upper = 8), bins) => 7,
        interval_censored(truncated(delay; upper = 20), bins) => 14,
        # These have mass on the top itself.
        interval_censored(truncated(Poisson(3.0); upper = 10), 1) => 10,
        interval_censored(truncated(Poisson(3.0); upper = 7), bins) => 7,
        truncated(daily(delay); upper = 10) => 10,
    )
    for (d, top) in cases
        @test maximum(d) == quantile(d, 1) == last(support(d)) == top
        @test pdf(d, top) > 0
        @test insupport(d, top)
        @test sum(pdf(d, support(d))) ≈ 1
        @test maximum(rand(Xoshiro(1), d, 1_000)) <= top
    end
    @test !insupport(daily(delay; upper = 10), 10)
    @test maximum(daily(delay)) == Inf
end

@testitem "the boundaries start at or below the law" begin
    using Distributions

    delay = Gamma(2.0, 1.5)
    starts = (
        delay => 0.0, truncated(delay; lower = 3) => 3.0,
        primary_censored(delay, Uniform(1, 2)) => 1.0,
        Normal(3, 2) => -Inf, Poisson(4.0) => 0.0,
    )
    for (law, start) in starts
        for first_boundary in (start, start - 1)
            ic = interval_censored(law, [first_boundary, 6.0, 8.0])
            @test pdf(ic, first_boundary) ≈ cdf(law, prevfloat(6.0))
            @test sum(pdf(ic, support(ic))) ≈ 1
        end
        above = isfinite(start) ? nextfloat(start) : -1.0e3
        remedies = ["[-Inf; boundaries]", "truncated(", "logmass(dist, a, b)"]
        @test_throws remedies interval_censored(law, [above, 6.0, 8.0])
    end
end

@testitem "boundaries from -Inf record the lowest values there" setup = [
    CensoringSetup,
] begin
    for law in (Normal(1.5, 4.0), primary_censored(Normal(1.5, 4.0), DAY))
        d = interval_censored(law, [-Inf; -5:20])
        @test pdf(d, -Inf) ≈ cdf(law, -5)
        @test pdf(d, -Inf) == pdf(d, -7.0)
        @test cdf(d, -5) ≈ cdf(law, -4)
        @test sum(pdf(d, support(d))) ≈ 1
        @test minimum(d) == quantile(d, 0.01) == -Inf
        draws = rand(Xoshiro(1), d, 5_000)
        share = count(==(-Inf), draws) / 5_000
        @test share ≈ cdf(law, -5) atol = 0.015
    end
end

@testitem "an interval holds the mass of the law between its ends" setup = [
    CensoringSetup,
] begin
    # The interval that holds each value. The last boundary also holds the mass
    # past it, so that interval reaches to infinity.
    above(d, lower) = truncated(d; lower)
    spread = [-5.0, -2.0, 1.0, 4.0]
    narrow = [2.0, 2.0001, 4.0, 4.0001]
    cases = (
        (Normal(5, 2), 1.0, 5.0, (5, 6)), (Normal(5, 2), 1.0, 5.9, (5, 6)),
        (Normal(5, 2), 1.0, 6.0, (6, 7)), (Normal(0, 1), 0.5, -1.3, (-1.5, -1)),
        (above(Normal(5, 2), 2), [2.0, 4.0], 2.0, (2, 4)),
        (above(Normal(5, 2), 2), [2.0, 4.0], 4.0, (4, Inf)),
        (above(Normal(0, 2), -5), spread, -5.0, (-5, -2)),
        (above(Normal(0, 2), -5), spread, -2.0, (-2, 1)),
        (above(Normal(0, 2), -5), spread, prevfloat(-2.0), (-5, -2)),
        (above(Normal(0, 2), -5), spread, 0.0, (-2, 1)),
        (above(Normal(0, 2), -5), spread, 3.9, (1, 4)),
        (above(Normal(0, 2), -5), spread, 4.0, (4, Inf)),
        (above(Normal(0, 2), -5), spread, 9.0, (4, Inf)),
        (above(Normal(5, 2), 2), narrow, 2.0, (2, 2.0001)),
        (above(Normal(5, 2), 2), narrow, 3.0, (2.0001, 4)),
        (above(Normal(5, 2), 2), narrow, 4.0, (4, 4.0001)),
    )
    for (law, intervals, x, (lower, upper)) in cases
        ic = interval_censored(law, intervals)
        mass = cdf(law, upper) - cdf(law, lower)
        @test insupport(ic, x)
        @test pdf(ic, x) ≈ mass
        @test logpdf(ic, x) ≈ log(mass)
        @test cdf(ic, x) ≈ cdf(law, upper)
        @test logccdf(ic, x) ≈ logccdf(law, upper)
    end

    # No interval holds these, or the law has no mass in the one that does.
    outside = (
        (above(Normal(0, 2), -5), spread, prevfloat(-5.0)),
        (Exponential(1), 1.0, -1.0),
        (truncated(Exponential(1.0); upper = 10.0), 0.5, 15.0),
        (Normal(5, 2), 1.0, Inf), (LogNormal(1, 0.5), 0.5, Inf),
    )
    for (law, intervals, x) in outside
        ic = interval_censored(law, intervals)
        @test pdf(ic, x) == 0
        @test logpdf(ic, x) == -Inf
    end
end

@testitem "interval helpers find the interval holding a value" begin
    using CensoredDistributions: _find_interval_index, _floor_to_interval

    floors = (
        (5.7, 1.0, 5.0), (5.7, 0.5, 5.5), (5.7, 2.0, 4.0), (0.0, 1.0, 0.0),
        (-1.3, 0.5, -1.5),
    )
    for (x, width, start) in floors
        @test _floor_to_interval(x, width) == start
    end
    # Zero is before the first boundary; the last index is at or after the last.
    indices = (
        -1.0 => 0, 0.0 => 1, 1.0 => 1, 2.0 => 2, 5.0 => 3, 10.0 => 4, 11.0 => 4,
    )
    for (x, index) in indices
        @test _find_interval_index(x, [0.0, 2.0, 5.0, 10.0]) == index
    end
end

@testitem "a vector evaluates the inner cdf once at each interval end" begin
    using Distributions
    using Distributions: ContinuousUnivariateDistribution

    struct Counted <: ContinuousUnivariateDistribution
        asked::Vector{Float64}
    end
    Distributions.minimum(::Counted) = 0.0
    Distributions.maximum(::Counted) = Inf
    Distributions.params(::Counted) = (3.0, 1.0)
    Distributions.cdf(d::Counted, x::Real) =
        (push!(d.asked, x); cdf(Gamma(3.0, 1.0), x))
    Distributions.logcdf(d::Counted, x::Real) = logcdf(Gamma(3.0, 1.0), x)
    Distributions.logccdf(d::Counted, x::Real) = logccdf(Gamma(3.0, 1.0), x)

    law = Counted(Float64[])
    for (intervals, ends) in (
            (0.5, [2.0, 2.5, 3.0, 3.5]), ([0.0, 2.0, 5.0], [2.0, 5.0]),
        )
        empty!(law.asked)
        xs = [3.2, 2.0, 2.3, 2.7, 3.0]
        masses = pdf(interval_censored(law, intervals), xs)
        @test sort(law.asked) == ends
        @test masses ≈ pdf.(interval_censored(Gamma(3.0, 1.0), intervals), xs)
    end
end

@testitem "IntervalCensored logpdf where the mass underflows" begin
    using Distributions

    # `pdf` is zero at both points, but the log mass is not -Inf.
    logdiff(a, b) = Float64(log(exp(big(a)) - exp(big(b))))
    d = Normal(3.0, 1.0)
    ic = interval_censored(d, 1.0)
    upper = logdiff(logccdf(d, 60.0), logccdf(d, 61.0))
    lower = logdiff(logcdf(d, -49.0), logcdf(d, -50.0))
    @test pdf(ic, 60.0) == 0
    @test pdf(ic, -50.0) == 0
    @test logpdf(ic, 60.0) ≈ upper
    @test logpdf(ic, -50.0) ≈ lower
    @test logpdf(ic, [60.0, 4.0, -50.0]) ≈ [upper, logpdf(ic, 4.0), lower]

    # Truncation divides it by the mass kept.
    kept = interval_censored(truncated(d; lower = 5), 1.0)
    @test logpdf(kept, 60.0) ≈ upper - logccdf(d, 5)
    @test only(logpdf(kept, [60.0])) ≈ upper - logccdf(d, 5)

    # The survival of a primary-censored law underflows as well. The value is
    # from Simpson's rule with 256 bits.
    exact = -496022.7264360725
    dic = double_interval_censored(d, Uniform(0, 1); interval = 1)
    @test logpdf(dic, 1.0e3) ≈ exact
    @test logpdf(dic, [1.0e3]) ≈ [exact]
end

@testitem "A day's score is never more than the mass a truncation keeps" begin
    using Distributions

    # `truncated` rounds the mass above a lower bound to nothing.
    delay = LogNormal(1.463, 0.02)
    none = interval_censored(truncated(delay; lower = 10), 1)
    @test logpdf(none, 11) == -Inf
    @test logpdf(none, [11, 12]) == [-Inf, -Inf]
    @test pdf(none, 11) == 0

    # It keeps the log of as little below an upper bound. The mass of day 8,
    # from the tails at its ends:
    delay = LogNormal(2.8, 0.02)
    little = interval_censored(truncated(delay; upper = 10), 1)
    below(x) = logcdf(delay, x)
    day = below(9) + log1p(-exp(below(8) - below(9)))
    @test logpdf(little, 8) ≈ day - below(10)
    @test logpdf(little, [8]) ≈ [day - below(10)]

    # Nearly all that is kept is in the last day, whose share can round to more
    # than one.
    for μ in 2.4:0.1:3.0, σ in 0.01:0.0005:0.03

        d = interval_censored(truncated(LogNormal(μ, σ); upper = 10), 1)
        @test 0 >= logpdf(d, 9) > -1.0e-3
        @test pdf(d, 9) <= 1
        @test only(logpdf(d, [9])) <= 0
    end
end

@testitem "IntervalCensored survival keeps its precision in the tail" begin
    using Distributions

    for inner in (
            Gamma(2.0, 1.5),
            primary_censored(Gamma(2.0, 1.5), Uniform(0, 1)),
        )
        ic = interval_censored(inner, 1.0)
        for x in (3.0, 40.0, 60.0, 90.0)
            @test logccdf(ic, x) ≈ logccdf(inner, x + 1)
        end
    end

    # A record right-censored at 60 scores the survival to its bound.
    pc = primary_censored(Gamma(2.0, 1.5), Uniform(0, 1))
    late = censored(interval_censored(pc, 1.0); upper = 60.0)
    @test logpdf(late, 60.0) ≈ logccdf(pc, 60.0)

    # Truncation removes the survival beyond its bound.
    survival(x) = exp(big(logccdf(pc, x)))
    for (lower, upper) in ((nothing, 70.0), (2.0, 12.0), (2.0, nothing))
        d = double_interval_censored(
            Gamma(2.0, 1.5), Uniform(0, 1); lower, upper, interval = 1
        )
        s_lower = lower === nothing ? big(1.0) : survival(lower)
        s_upper = upper === nothing ? big(0.0) : survival(upper)
        for x in (3.0, 9.0)
            s = (survival(x + 1) - s_upper) / (s_lower - s_upper)
            @test logccdf(d, x) ≈ log(s)
        end
    end

    # All the mass is above the first interval, or below the last.
    ic = interval_censored(Uniform(1.0, 4.0), 1.0)
    @test ccdf(ic, 0.0) == 1
    @test logccdf(ic, 0.0) == 0
    @test ccdf(ic, 3.0) == 0
    @test logccdf(ic, 3.0) == -Inf
end

@testitem "a quantile starts the interval holding the law's" setup = [
    CensoringSetup,
] begin
    u = range(1.0e-4, 1 - 1.0e-4; length = 2000)
    d = daily(LogNormal(-0.1, 0.8))
    @test quantile.(d, u) == floor.(quantile.(Ref(get_dist(d)), u))

    b = [0.0, 2.0, 5.0, 8.0]
    law = Gamma(2.0, 2.0)
    ic = interval_censored(law, b)
    for p in (0.1, 0.5, 0.9)
        @test quantile(ic, p) == b[searchsortedlast(b, quantile(law, p))]
    end
end

@testitem "Batched boundary CDFs match the scalar evaluations" begin
    using Distributions
    using ConvolvedDistributions: ExponentiallyTilted, NumericSolver

    pcs = (
        primary_censored(Gamma(2.0, 1.5), Uniform(0.0, 1.0)),
        primary_censored(Gamma(0.7, 3.0), Uniform(0.0, 1.0)),
        primary_censored(LogNormal(1.5, 0.75), Uniform(0.0, 1.0)),
        primary_censored(Weibull(1.5, 3.0), Uniform(0.0, 2.0)),
        primary_censored(
            Gamma(2.0, 1.5), Uniform(0.0, 1.0); method = NumericSolver()
        ),
        primary_censored(Gamma(2.0, 1.5), ExponentiallyTilted(0.0, 1.0, 1.5)),
        primary_censored(Exponential(2.0), Uniform(0.0, 1.0)),
        primary_censored(Frechet(3.0, 2.0), Uniform(0.0, 1.0)),
    )
    xs = collect(0.5:1.0:60.5)
    for dist in pcs
        @test CensoredDistributions._batched_cdf(dist, xs) ≈
            [cdf(dist, x) for x in xs] rtol = 1.0e-7
    end
end

@testitem "Interval-censored cdf at the edges of a truncated support" begin
    using Distributions

    pc = primary_censored(Gamma(2.0, 1.5), Uniform(0.0, 1.0))
    d = interval_censored(truncated(pc, 2.0, 5.0), 1.0)
    # Every interval end here is at or past an edge.
    @test cdf(d, [-3.0, 0.0, 1.0]) == zeros(3)
    @test cdf(d, [4.0, 5.0, 9.0]) == ones(3)
    @test pdf(d, [0.0, 1.0, 5.0, 9.0]) == zeros(4)
    @test sum(pdf(d, [2.0, 3.0, 4.0])) ≈ 1

    # Rounding leaves no mass below a lower bound either.
    from_day_one = double_interval_censored(
        LogNormal(1.5, 0.75), Uniform(0, 1); lower = 1, upper = 10, interval = 1
    )
    @test pdf(from_day_one, 0) == 0
    @test sum(pdf(from_day_one, 1:9)) ≈ 1
end

@testitem "Batched interval-censored cdf matches the scalar cdf" begin
    using Distributions

    ds = (
        double_interval_censored(Gamma(2.0, 1.5), Uniform(0, 1); interval = 1),
        double_interval_censored(
            Gamma(2.0, 1.5), Uniform(0, 1); interval = 1, upper = 15
        ),
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 1); interval = 0.5, upper = 20
        ),
        interval_censored(
            primary_censored(Gamma(2.0, 1.5), Uniform(0, 1)),
            [0.0, 1.0, 3.0, 7.0, 20.0]
        ),
    )
    xs = [collect(0.0:1.0:40.0); [-1.0, 2.5, 100.0, 7.0]]
    for d in ds
        @test cdf(d, xs) ≈ [cdf(d, x) for x in xs] rtol = 1.0e-12
    end
end

@testitem "Interval censoring groups a discrete law exactly" begin
    using Distributions

    # A count law with only the duck-typed methods.
    struct DuckCount end
    Base.eltype(::Type{DuckCount}) = Int
    Base.minimum(::DuckCount) = 0
    Base.maximum(::DuckCount) = Inf
    for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf)
        @eval Distributions.$f(::DuckCount, x::Real) = $f(Poisson(9.0), x)
    end

    daily = double_interval_censored(
        Gamma(2.0, 4.0), Uniform(0, 1); interval = 1
    )
    # Every point of these laws is an integer, so an interval's mass is a sum.
    laws = (
        Poisson(9.0), NegativeBinomial(3.0, 0.2), Binomial(30, 0.3),
        Dirac(7), Skellam(3.0, 4.0), DuckCount(), daily,
    )
    mass(d, a, b) = sum(pdf(d, k) for k in a:(b - 1); init = 0.0)
    for d in laws, w in (1, 3, 7)
        ic = interval_censored(d, w)
        starts = (-3w):w:(8w)
        masses = [mass(d, a, a + w) for a in starts]
        @test pdf.(ic, starts) ≈ masses atol = 1.0e-12
        @test pdf(ic, collect(starts)) ≈ masses atol = 1.0e-12
        @test logpdf(ic, collect(starts)) ≈ log.(masses) atol = 1.0e-9
        @test cdf.(ic, starts) ≈ [cdf(d, a + w - 1) for a in starts]
        @test cdf(ic, collect(starts)) ≈ cdf.(ic, starts)
        @test ccdf.(ic, starts) ≈ [ccdf(d, a + w - 1) for a in starts]
    end
    # The last boundary keeps the mass past it.
    d = Poisson(9.0)
    ic = interval_censored(d, [0, 9, 12])
    @test pdf(ic, [0, 9, 12]) ≈ [mass(d, 0, 9), mass(d, 9, 12), ccdf(d, 11)]
end

@testitem "Interval censoring a discrete law agrees with its draws" begin
    using Distributions, Random

    ic = interval_censored(Poisson(9.0), 7)
    draws = rand(Xoshiro(1), ic, 100_000)
    for a in (0, 7, 14)
        @test count(==(a), draws) / 1.0e5 ≈ pdf(ic, a) atol = 5.0e-3
    end
    @test quantile(ic, cdf(Poisson(9.0), 6) - 1.0e-6) == 0
    @test quantile(ic, cdf(Poisson(9.0), 6) + 1.0e-6) == 7
end

@testitem "Censoring refuses a law with mass it cannot place" begin
    using Distributions

    # Right censoring puts mass on the bound, so it goes last.
    d = Gamma(2.0, 1.5)
    @test_throws ArgumentError interval_censored(censored(d; upper = 10), 1)
    @test_throws ArgumentError interval_censored(
        censored(d; upper = 10), [0, 5, 10]
    )
    late = censored(interval_censored(d, 1); upper = 10)
    @test pdf(late, 10) ≈ ccdf(d, 10)

    # Quadrature would miss a point mass altogether.
    @test_throws ArgumentError primary_censored(
        Poisson(3.0) + 0.5, Uniform(0, 1)
    )
    # A count law has an exact route.
    pc = primary_censored(Poisson(3.0), Uniform(0, 1))
    ref = sum(cdf(Poisson(3.0), 4.7 - u) for u in 0.0005:0.001:1) / 1000
    @test cdf(pc, 4.7) ≈ ref atol = 1.0e-3
end

@testitem "Integer interval boundaries score in batches" begin
    using Distributions

    d = interval_censored(Gamma(2.0, 1.5), [0, 2, 5])
    x = [0, 2, 3, 5, 7]
    @test pdf(d, x) ≈ pdf.(d, x)
    @test logpdf(d, x) ≈ logpdf.(d, x)
    @test sum(pdf(d, [0, 2, 5])) ≈ 1
end

@testitem "Truncated survival near an upper bound far in the tail" begin
    using Distributions

    # The CDF is one at both 150 and 152, so the mass between them has to come
    # from the log survival. Exact value by quadrature in `BigFloat`.
    d = interval_censored(truncated(Gamma(2.5, 2.0); upper = 152), 1)
    @test logccdf(d, 149) ≈ -69.2587833637717 rtol = 1.0e-10
end

@testitem "Truncated interval masses are accurate far into the tail" begin
    using Distributions

    # Survival of `Gamma(2, 3 / 2)` plus a uniform day, for `x >= 1`.
    part(a) = 1.5 * (2 + a / 1.5) * exp(-a / 1.5)
    sf(x) = part(big(x) - 1) - part(big(x))
    ys = [5, 14, 25, 45, 58]
    exact = [Float64((sf(y) - sf(y + 1)) / (1 - sf(60))) for y in ys]
    d = double_interval_censored(
        Gamma(2.0, 1.5), Uniform(0, 1); upper = 60, interval = 1
    )
    # A mass is right to about 1e-12, and its log to nine digits.
    for (f, atol, exact) in (
            (pdf, 1.0e-12, exact), (logpdf, 1.0e-10, log.(exact)),
        )
        @test f.(d, ys) ≈ exact atol = atol
        @test f(d, ys) ≈ exact atol = atol
    end
end

@testitem "Interval censoring groups a truncated count exactly" begin
    using Distributions

    # Bounds inside an interval, on its start, and just before its end.
    for law in (Poisson(9.0), NegativeBinomial(3.0, 0.2), Binomial(30, 0.3)),
            (lo, hi) in ((3, 17), (7, 14), (0, 13), (5, nothing), (nothing, 16))

        d = interval_censored(truncated(law, lo, hi), 7)
        a, b = something(lo, 0), something(hi, 400)
        mass(l, u) = sum(pdf(law, k) for k in max(l, a):min(u, b); init = 0.0)
        total = mass(0, 400)
        starts = -7:7:28
        exact = [mass(s, s + 6) / total for s in starts]
        @test pdf.(d, starts) ≈ exact atol = 1.0e-13
        @test pdf(d, collect(starts)) ≈ exact atol = 1.0e-13
        @test cdf.(d, starts) ≈ cumsum(exact) atol = 1.0e-13
        @test cdf(d, collect(starts)) ≈ cumsum(exact) atol = 1.0e-13
        @test sum(pdf.(d, 0:7:399)) ≈ 1
    end
end

@testitem "Interval censoring a count is accurate in both tails" begin
    using Distributions

    exact(law, r) = Float64(sum(big(pdf(law, k)) for k in r))
    for (law, starts) in (
            (Poisson(9.0), (0, 28, 70)), (Poisson(200.0), (49, 350)),
            (NegativeBinomial(3.0, 0.2), (0, 140)),
            (Binomial(300, 0.3), (14, 203)),
        )
        d = interval_censored(law, 7)
        for s in starts
            mass = exact(law, s:(s + 6))
            @test pdf(d, s) ≈ mass atol = 1.0e-12
            @test logpdf(d, s) ≈ log(mass) rtol = 1.0e-9
            @test only(logpdf(d, [s])) ≈ log(mass) rtol = 1.0e-9
        end
    end
    d = interval_censored(Poisson(9.0), [0, 6, 11, 20])
    @test pdf(d, 6) ≈ exact(Poisson(9.0), 6:10)
    @test pdf(interval_censored(Poisson(3.0), 1), 0) ≈ exp(-3)
end

@testitem "Multiples of a decimal interval width start their interval" begin
    using Distributions

    # The mass of `Exponential(1)` from `n * w` to `(n + 1) * w`.
    mass(n, w) = exp(-n * w) * -expm1(-w)
    for w in (0.1, 0.2, 0.7, 1.1)
        d = interval_censored(Exponential(1.0), w)
        ns = 0:60
        # The same grid values from multiplying and as typed decimals.
        for x in (ns .* w, round.(ns .* w; digits = 1), (ns .+ 0.5) .* w)
            @test pdf.(d, x) ≈ mass.(ns, w) rtol = 1.0e-10
            @test pdf(d, collect(x)) ≈ mass.(ns, w) rtol = 1.0e-10
            @test cdf.(d, x) ≈ -expm1.(-(ns .+ 1) .* w)
        end
        # A value just below a multiple stays in the interval before it.
        @test pdf.(d, ns[2:end] .* w .* (1 - 1.0e-9)) ≈
            mass.(ns[1:(end - 1)], w) rtol = 1.0e-10
    end
end

@testitem "A vector of mixed number types scores like its values" begin
    using Distributions

    d = double_interval_censored(Gamma(2.0, 1.5), Uniform(0, 1); interval = 1)
    x = Real[0, 1.0, 2.5f0, 3]
    for f in (pdf, logpdf, cdf)
        @test f(d, x) ≈ f.(d, x)
        @test eltype(f(d, x)) == Float64
    end
end

@testitem "Moments of an interval-censored law are sums over its intervals" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: cumulants

    # The sums taken directly, further than any of these laws reaches.
    function check(d, values)
        masses = pdf(d, collect(values))
        centre = sum(values .* masses)
        @test mean(d) ≈ centre rtol = 1.0e-6
        @test var(d) ≈ sum((values .- centre) .^ 2 .* masses) rtol = 1.0e-6
        @test std(d) ≈ sqrt(var(d))
        # The third and fourth moments, scaled by the spread.
        scaled(k) = sum(((values .- centre) ./ std(d)) .^ k .* masses)
        @test skewness(d) ≈ scaled(3) rtol = 1.0e-6 atol = 1.0e-9
        @test kurtosis(d) ≈ scaled(4) - 3 rtol = 1.0e-6 atol = 1.0e-9
        @test all(
            isapprox.(
                cumulants(d),
                (
                    mean(d), var(d), skewness(d) * std(d)^3,
                    kurtosis(d) * var(d)^2,
                )
            )
        )
    end
    check(daily(Gamma(2.0, 1.0); upper = 15), 0:14)
    check(daily(Gamma(2.0, 1.0); lower = 3), 3:100)
    check(daily(), 0:100_000)
    check(daily(LogNormal(5.5, 0.02)), 0:2_000)
    check(daily(Normal(3, 2)), -100:100)
    check(interval_censored(LogNormal(2.0, 0.5), 7), 0:7:7_000)
    check(interval_censored(Gamma(2.0, 1.0), 0.5), 0:0.5:100)
    check(interval_censored(Gamma(2.0, 1.0), [0.0, 2.0, 5.0]), [0.0, 2.0, 5.0])
    # A small part of the mass sits far from the rest.
    apart = MixtureModel([Normal(2, 0.1), Normal(5_000, 0.1)], [0.9999, 0.0001])
    check(interval_censored(apart, 1), 0:6_000)
    # All of it is in one interval.
    @test mean(interval_censored(Normal(4.5, 0.01), 1)) ≈ 4
    @test var(interval_censored(Normal(4.5, 0.01), 1)) ≈ 0 atol = 1.0e-12
    @test all(
        isapprox.(
            cumulants(interval_censored(Normal(4.5, 0.01), 1)), (4, 0, 0, 0);
            atol = 1.0e-12
        )
    )

    # The mean is infinite.
    @test_throws "too heavy" mean(interval_censored(Pareto(0.9, 1.0), 1))
end

@testitem "Laws in whole days add exactly" setup = [CensoringSetup] begin
    using ConvolvedDistributions: convolved, cumulants

    first_, second = daily(Gamma(2.0, 1.0)), daily(LogNormal(1.0, 0.5))
    total = convolved(first_, second)
    for day in (0, 3, 10)
        exact = sum(pdf(first_, k) * pdf(second, day - k) for k in 0:day)
        @test pdf(total, day) ≈ exact
    end
    @test cdf(total, 6) ≈ sum(pdf(total, k) for k in 0:6)
    @test mean(total) ≈ mean(first_) + mean(second)
    @test all(cumulants(total) .≈ cumulants(first_) .+ cumulants(second))

    both = MixtureModel([first_, second], [0.3, 0.7])
    cut = truncated(interval_censored(Gamma(2.0, 1.0), 1); upper = 6)
    for law in (both, cut, MixtureModel([cut, cut]))
        @test pdf(convolved(law, second), 4) ≈
            sum(pdf(law, k) * pdf(second, 4 - k) for k in 0:4)
    end
    @test pdf(convolved(total, first_), 4) ≈
        sum(pdf(total, k) * pdf(first_, 4 - k) for k in 0:4)
end

@testitem "Draws of laws in whole days are floats" setup = [CensoringSetup] begin
    using ConvolvedDistributions: convolved
    using Random: Xoshiro, rand!

    law, long = daily(), daily(LogNormal(40.0, 5.0))
    @test eltype(law) == eltype(latent(law)) == Float64
    @test rand(Xoshiro(1), law) isa Float64
    @test rand!(Xoshiro(1), law, zeros(3)) == rand(Xoshiro(1), law, 3)
    for draws in (
            rand(law, 5), rand(law, 2, 2), rand(truncated(law; upper = 8), 5),
            rand(censored(law; upper = 3), 5), rand(convolved(law, law), 5),
            rand(product_distribution([law, law]), 5),
            # These do not fit in an `Int`.
            rand(product_distribution([long, long]), 5),
        )
        @test eltype(draws) == Float64
    end

    # A mixture draws what its components would, in floats.
    half = interval_censored(LogNormal(1.5, 0.75), 0.5)
    whole = interval_censored(LogNormal(1.5, 0.75), 1)
    for parts in (
            [law, law], [whole, law], [whole, half], [long, long],
            fill(truncated(whole; upper = 9), 2),
            fill(censored(whole; upper = 9), 2),
        )
        mixture, rng = MixtureModel(parts), Xoshiro(1)
        draws = rand(Xoshiro(1), mixture, 50)
        @test eltype(draws) == Float64
        @test draws == [rand(rng, mixture) for _ in 1:50]
    end
end
