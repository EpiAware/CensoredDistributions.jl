@testitem "Test IntervalCensored constructor" begin
    using Distributions

    # Test regular interval construction
    d = Normal(0, 1)
    ic_regular = interval_censored(d, 1.0)
    @test typeof(ic_regular) <: CensoredDistributions.IntervalCensored
    @test ic_regular.dist === d
    @test ic_regular.boundaries == 1.0
    @test CensoredDistributions.is_regular_intervals(ic_regular) == true

    # Test arbitrary interval construction
    intervals = [0.0, 2.0, 5.0, 10.0]
    ic_arbitrary = interval_censored(d, intervals)
    @test typeof(ic_arbitrary) <: CensoredDistributions.IntervalCensored
    @test ic_arbitrary.dist === d
    @test ic_arbitrary.boundaries == intervals
    @test CensoredDistributions.is_regular_intervals(ic_arbitrary) == false

    # Test constructor error handling
    @test_throws ArgumentError interval_censored(d, 0.0)  # Zero interval
    @test_throws ArgumentError interval_censored(d, -1.0)  # Negative interval
    @test_throws ArgumentError interval_censored(d, [1.0])  # Too few boundaries
    # Unsorted boundaries
    @test_throws ArgumentError interval_censored(d, [2.0, 1.0])
    # Non-increasing boundaries
    @test_throws ArgumentError interval_censored(d, [1.0, 1.0, 2.0])
end

@testitem "IntervalCensored distribution interface: regular intervals" begin
    using Distributions
    using Random

    d = LogNormal(1.0, 0.5)
    interval = 0.5
    ic = interval_censored(d, interval)

    # Test basic properties
    @test minimum(ic) == CensoredDistributions._floor_to_interval(
        minimum(d), interval
    )
    @test maximum(ic) == CensoredDistributions._floor_to_interval(
        maximum(d), interval
    )

    # Test params
    p = params(ic)
    @test p == (params(d)..., interval)

    # Test insupport - checks underlying distribution support
    @test insupport(ic, 0.0) == true  # In LogNormal support
    @test insupport(ic, 0.5) == true
    @test insupport(ic, 1.0) == true
    @test insupport(ic, 0.3) == true  # In LogNormal support
    @test insupport(ic, -1.0) == false  # Negative, not in LogNormal support
end

@testitem "IntervalCensored distribution interface: arbitrary intervals" begin
    using Distributions

    d = Normal(5, 2)
    intervals = [0.0, 2.0, 5.0, 10.0]
    ic = interval_censored(d, intervals)

    # Test basic properties
    @test minimum(ic) == 0.0  # First interval boundary
    @test maximum(ic) == 10.0  # Mass at or above the last boundary sits on it

    # Test params
    p = params(ic)
    @test p == (params(d)..., intervals)

    # Test insupport - checks underlying distribution support
    @test insupport(ic, 0.0) == true  # In Normal support
    @test insupport(ic, 2.0) == true
    @test insupport(ic, 5.0) == true
    @test insupport(ic, 10.0) == true
    @test insupport(ic, 1.0) == true  # In Normal support
    @test insupport(ic, 3.0) == true  # In Normal support
end

@testitem "Test IntervalCensored pdf/cdf - regular intervals" begin
    using Distributions

    d = Normal(5, 2)
    interval = 1.0
    ic = interval_censored(d, interval)

    # Test pdf
    x = 5.0
    expected_pdf = cdf(d, x + interval) - cdf(d, x)
    @test pdf(ic, x) ≈ expected_pdf

    # Test logpdf
    @test logpdf(ic, x) ≈ log(expected_pdf)

    # Test cdf - P(Y <= x) is the underlying cdf at the end of x's interval
    @test cdf(ic, 5.3) ≈ cdf(d, 6.0)  # 5.3 is in [5, 6)
    @test cdf(ic, 5.9) ≈ cdf(d, 6.0)  # 5.9 is in [5, 6)
    @test cdf(ic, 6.0) ≈ cdf(d, 7.0)  # 6.0 is in [6, 7)
    @test cdf(ic, 5.3) ≈ sum(pdf(ic, k) for k in -20.0:1.0:5.0)

    # Test ccdf and log versions
    @test ccdf(ic, x) ≈ 1 - cdf(ic, x)
    @test logcdf(ic, x) ≈ log(cdf(ic, x))
    @test logccdf(ic, x) ≈ log(ccdf(ic, x))
end

@testitem "Test IntervalCensored pdf/cdf - arbitrary intervals" begin
    using Distributions

    d = Normal(5, 2)
    intervals = [0.0, 2.0, 5.0, 10.0]
    ic = interval_censored(d, intervals)

    # Test pdf for values in intervals
    @test pdf(ic, 1.0) ≈ cdf(d, 2.0)  # In [0, 2), with the lower tail on 0
    @test pdf(ic, 3.0) ≈ cdf(d, 5.0) - cdf(d, 2.0)  # In [2, 5]
    @test pdf(ic, 7.0) ≈ cdf(d, 10.0) - cdf(d, 5.0)  # In [5, 10]

    # Test pdf outside intervals
    @test pdf(ic, -1.0) ≈ 0.0  # Before first interval
    @test pdf(ic, 11.0) ≈ ccdf(d, 10.0)  # Upper tail sits on the last boundary

    # Test cdf - the underlying cdf at the end of the containing interval
    @test cdf(ic, 1.0) ≈ cdf(d, 2.0)  # In [0, 2), use 2
    @test cdf(ic, 3.0) ≈ cdf(d, 5.0)  # In [2, 5), use 5
    @test cdf(ic, 7.0) ≈ cdf(d, 10.0)  # In [5, 10), use 10
    @test cdf(ic, -1.0) ≈ 0.0  # Before intervals
    @test cdf(ic, 11.0) ≈ 1.0  # After intervals, including the upper tail
end

@testitem "Test IntervalCensored single interval compatibility" begin
    using Distributions

    # Test single interval case - should work same as multiple intervals
    d = Normal(5, 2)
    ic = interval_censored(d, [2.0, 4.0])

    # pdf at boundary points should work
    @test pdf(ic, 2.0) > 0
    @test pdf(ic, 4.0) ≈ ccdf(d, 4.0)  # Upper tail sits on the last boundary

    # Should behave consistently with multi-interval case
    ic_multi = interval_censored(d, [2.0, 4.0, 6.0])
    @test pdf(ic, 2.0) ≈ pdf(ic_multi, 2.0)
end

@testitem "Test IntervalCensored sampling - regular intervals" begin
    using Distributions
    using Random
    using Statistics

    rng = MersenneTwister(123)
    d = Normal(5, 2)
    interval = 0.5
    ic = interval_censored(d, interval)

    # Generate samples
    n_samples = 10000
    samples = rand(rng, ic, n_samples)

    # All samples should be multiples of the interval
    @test all(s % interval ≈ 0.0 for s in samples)

    # Samples should be discretized versions of the underlying distribution
    # Test by checking that sample mean is close to discretized mean
    continuous_samples = rand(MersenneTwister(123), d, n_samples)
    discretized_samples = [
        CensoredDistributions._floor_to_interval(s, interval)
            for s in continuous_samples
    ]
    @test mean(samples) ≈ mean(discretized_samples) rtol = 0.1
end

@testitem "Test IntervalCensored sampling - arbitrary intervals" begin
    using Distributions
    using Random

    rng = MersenneTwister(456)
    d = Normal(5, 2)

    # Test single interval case - should return interval boundaries based on
    # where samples fall
    ic_single = interval_censored(d, [2.0, 4.0])
    samples_single = rand(rng, ic_single, 100)
    # Samples should be interval boundaries
    @test all(s in [2.0, 4.0] for s in samples_single)

    # Test multiple intervals case
    intervals = [0.0, 2.0, 5.0, 10.0]
    ic_multi = interval_censored(d, intervals)
    samples_multi = rand(rng, ic_multi, 1000)

    # When sampling from intervals, we get the lower bound of the interval
    # containing the sample
    unique_samples = unique(samples_multi)
    @test all([s in intervals for s in unique_samples])

    # Roughly check distribution of samples across intervals
    # Most samples should be in middle interval [2.0, 5.0] for Normal(5, 2)
    count_middle = sum([s == 2.0 for s in samples_multi])
    # At least 30% in middle interval
    @test count_middle > length(samples_multi) * 0.3
end

@testitem "Test IntervalCensored with negative boundaries" begin
    using Distributions
    using Random

    rng = MersenneTwister(789)
    d = Normal(0, 2)  # Centered at 0, samples can be negative or positive

    # Test with boundaries including negative values
    # Creates intervals [-5,-2), [-2,1), [1,4)
    boundaries = [-5.0, -2.0, 1.0, 4.0]
    ic = interval_censored(d, boundaries)

    # Test sampling
    samples = rand(rng, ic, 1000)
    unique_samples = unique(samples)
    @test all([s in boundaries for s in unique_samples])
    @test length(unique_samples) >= 2  # Should see multiple boundaries
    @test any(s < 0 for s in samples)  # Should have some negative samples

    # Test pdf at each boundary
    @test pdf(ic, -5.0) > 0  # Should have mass in first interval [-5,-2)
    @test pdf(ic, -2.0) > 0  # Should have mass in second interval [-2,1)
    @test pdf(ic, 1.0) > 0   # Should have mass in third interval [1,4)
    @test pdf(ic, 4.0) ≈ ccdf(d, 4.0)  # Upper tail sits on the last boundary

    # Test cdf behavior
    @test cdf(ic, -6.0) ≈ 0.0  # Before first boundary
    @test cdf(ic, -5.0) ≈ cdf(d, -2.0)  # In [-5, -2)
    @test cdf(ic, -2.0) ≈ cdf(d, 1.0)  # In [-2, 1)
    @test cdf(ic, 1.0) ≈ cdf(d, 4.0)    # In [1, 4)
    @test cdf(ic, 5.0) ≈ 1.0    # Beyond last boundary, including the upper tail

    # Test distribution interface
    @test minimum(ic) == -5.0  # Should be first boundary
    @test maximum(ic) == 4.0   # The upper tail sits on the last boundary
    @test insupport(ic, -5.0) == true
    @test insupport(ic, -2.0) == true
    @test insupport(ic, 1.0) == true
    @test insupport(ic, 4.0) == true  # Boundary is in support
    @test insupport(ic, 0.0) == true  # In Normal support

    # Test interval bounds computation
    # In [-5,-2): the first interval also carries the mass below -5
    lower, upper = CensoredDistributions._get_interval_bounds(ic, -3.0)
    @test lower == -Inf && upper == -2.0

    # In [-2,1) interval
    lower, upper = CensoredDistributions._get_interval_bounds(ic, 0.0)
    @test lower == -2.0 && upper == 1.0

    # In [1,4) interval
    lower, upper = CensoredDistributions._get_interval_bounds(ic, 2.0)
    @test lower == 1.0 && upper == 4.0

    # Outside boundaries
    # Before first
    lower, upper = CensoredDistributions._get_interval_bounds(ic, -10.0)
    @test isnan(lower) && isnan(upper)

    # At or after the last boundary: the upper tail sits on it
    lower, upper = CensoredDistributions._get_interval_bounds(ic, 10.0)
    @test lower == 4.0 && upper == Inf
end

@testitem "Test IntervalCensored _floor_to_interval helper" begin
    # Test the _floor_to_interval function
    @test CensoredDistributions._floor_to_interval(5.7, 1.0) == 5.0
    @test CensoredDistributions._floor_to_interval(5.7, 0.5) == 5.5
    @test CensoredDistributions._floor_to_interval(5.7, 2.0) == 4.0
    @test CensoredDistributions._floor_to_interval(0.0, 1.0) == 0.0
    @test CensoredDistributions._floor_to_interval(-1.3, 0.5) == -1.5
end

@testitem "Test IntervalCensored _find_interval_index helper" begin
    intervals = [0.0, 2.0, 5.0, 10.0]

    # Test values in intervals
    # In [0, 2]
    @test CensoredDistributions._find_interval_index(1.0, intervals) == 1
    # In [2, 5]
    @test CensoredDistributions._find_interval_index(3.0, intervals) == 2
    # In [5, 10]
    @test CensoredDistributions._find_interval_index(7.0, intervals) == 3

    # Test boundary values
    # At 0
    @test CensoredDistributions._find_interval_index(0.0, intervals) == 1
    # At 2
    @test CensoredDistributions._find_interval_index(2.0, intervals) == 2
    # At 5
    @test CensoredDistributions._find_interval_index(5.0, intervals) == 3

    # Test outside intervals
    # Before
    @test CensoredDistributions._find_interval_index(-1.0, intervals) == 0
    # After (at last boundary)
    @test CensoredDistributions._find_interval_index(10.0, intervals) == 4
    # After
    @test CensoredDistributions._find_interval_index(11.0, intervals) == 4
end

@testitem "IntervalCensored logpdf extreme values and -Inf edge cases" begin
    using Distributions

    # Test with regular intervals
    d = Normal(5, 2)
    interval = 1.0
    ic = interval_censored(d, interval)

    # Test out-of-support values for underlying distribution
    # For Normal distribution, all real values are technically in support
    # but we can test extreme values
    @test !isnan(logpdf(ic, -1.0e10))  # Very large negative value
    @test !isnan(logpdf(ic, 1.0e10))   # Very large positive value
    @test isfinite(logpdf(ic, -1.0e10)) || logpdf(ic, -1.0e10) == -Inf
    @test isfinite(logpdf(ic, 1.0e10)) || logpdf(ic, 1.0e10) == -Inf

    # Test with bounded distribution
    bounded_dist = truncated(Exponential(1.0), 0.0, 10.0)
    ic_bounded = interval_censored(bounded_dist, 0.5)

    # Test values outside underlying distribution support
    # Negative (outside Exponential support)
    @test logpdf(ic_bounded, -1.0) == -Inf
    @test logpdf(ic_bounded, -100.0) == -Inf  # Large negative
    @test logpdf(ic_bounded, 15.0) == -Inf   # Above truncation bound

    # Test with arbitrary intervals
    intervals = [0.0, 2.0, 5.0, 8.0]
    ic_arb = interval_censored(Normal(3, 1), intervals)

    # Test values outside interval boundaries
    @test logpdf(ic_arb, -5.0) == -Inf   # Before first interval
    # The upper tail sits on the last boundary
    @test logpdf(ic_arb, 12.0) ≈ logccdf(Normal(3, 1), 8.0)
    @test logpdf(ic_arb, 8.0) ≈ logccdf(Normal(3, 1), 8.0)
    @test logpdf(ic_arb, 0.0) > -Inf    # At lower boundary (has mass)
    @test logpdf(ic_arb, 2.0) > -Inf    # At interval boundary (has mass)
    @test logpdf(ic_arb, 5.0) > -Inf    # At interval boundary (has mass)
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

    # The survival of a primary-censored law underflows as well.
    dic = double_interval_censored(d, Uniform(0, 1); interval = 1)
    @test logpdf(dic, 1.0e3) == -Inf
    @test logpdf(dic, [1.0e3]) == [-Inf]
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

@testitem "Test IntervalCensored logpdf numerical stability" begin
    using Distributions

    # Test with very small intervals that might cause numerical issues
    d = Normal(0, 1)
    tiny_interval = 1.0e-10
    ic_tiny = interval_censored(d, tiny_interval)

    # Test values that should have very small probability mass
    test_vals = [0.0, 1.0e-11, 5.0, -3.0]
    for x in test_vals
        logpdf_val = logpdf(ic_tiny, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
        @test logpdf_val <= 0.0  # Log probability should be ≤ 0
    end

    # Test with very wide intervals
    huge_interval = 1.0e10
    ic_huge = interval_censored(d, huge_interval)

    for x in test_vals
        logpdf_val = logpdf(ic_huge, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
        @test logpdf_val <= 0.0
    end

    # Test with extreme distribution parameters
    extreme_dist = Normal(1.0e6, 1.0e-6)  # Very concentrated distribution
    ic_extreme = interval_censored(extreme_dist, 1.0)

    # Test near the distribution centre
    centre = 1.0e6
    nearby_vals = [centre - 1.0, centre, centre + 1.0]
    for x in nearby_vals
        logpdf_val = logpdf(ic_extreme, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
    end
end

@testitem "Test IntervalCensored logpdf with degenerate cases" begin
    using Distributions

    # Test with very narrow arbitrary intervals
    d = Normal(5, 2)
    narrow_intervals = [4.99999, 5.00001]  # Very narrow interval around mean
    ic_narrow = interval_censored(d, narrow_intervals)

    # Most values should return -Inf except those in the narrow interval
    @test logpdf(ic_narrow, 4.0) == -Inf   # Outside interval
    # Upper tail on the last boundary
    @test logpdf(ic_narrow, 6.0) ≈ logccdf(d, 5.00001)
    @test logpdf(ic_narrow, 4.99999) > -Inf  # At interval boundary

    # Test with very narrow intervals (nearly degenerate case)
    narrow_intervals = [2.0, 2.0001, 4.0, 4.0001]  # Very narrow intervals
    ic_narrow2 = interval_censored(d, narrow_intervals)

    # Should have very little mass in these narrow intervals
    @test logpdf(ic_narrow2, 2.0) > -Inf   # At narrow interval start
    @test logpdf(ic_narrow2, 4.0001) ≈ logccdf(d, 4.0001)  # Upper tail atom
    @test logpdf(ic_narrow2, 1.0) == -Inf  # Outside all intervals

    # Test with minimum gap intervals
    min_gap_intervals = [0.0, 1.0, 1.0001, 2.0]  # Minimum allowed gap
    ic_min_gap = interval_censored(d, min_gap_intervals)

    # Should handle minimum gaps properly
    @test logpdf(ic_min_gap, 0.5) > -Inf   # In first interval
    @test logpdf(ic_min_gap, 1.5) > -Inf   # In second interval
    @test logpdf(ic_min_gap, 1.0) > -Inf   # At first interval boundary
end

@testitem "Test IntervalCensored logpdf consistency and edge cases" begin
    using Distributions

    # Test consistency between pdf and logpdf
    d = LogNormal(1, 0.5)
    ic = interval_censored(d, 0.5)

    test_values = [0.5, 1.0, 2.0, 3.5, 5.0]
    for x in test_values
        pdf_val = pdf(ic, x)
        logpdf_val = logpdf(ic, x)

        if pdf_val > 0
            @test logpdf_val ≈ log(pdf_val) rtol = 1.0e-12
            @test pdf_val ≈ exp(logpdf_val) rtol = 1.0e-12
        else
            @test logpdf_val == -Inf
            @test pdf_val == 0.0
        end
    end

    # Test that logpdf handles _get_interval_bounds edge cases
    intervals = [-5.0, 0.0, 5.0]
    ic_mixed = interval_censored(Normal(0, 2), intervals)

    # Test values that return NaN from _get_interval_bounds
    extreme_vals = [-100.0, 100.0]
    for x in extreme_vals
        lower, upper = CensoredDistributions._get_interval_bounds(ic_mixed, x)
        if isnan(lower) || isnan(upper)
            @test logpdf(ic_mixed, x) == -Inf
        end
    end

    # Test special floating point values
    @test logpdf(ic, NaN) == -Inf || isnan(logpdf(ic, NaN))
    @test logpdf(ic, Inf) == -Inf
    @test logpdf(ic, -Inf) == -Inf
end

@testitem "IntervalCensored logpdf with different underlying laws" begin
    using Distributions

    # Test with various underlying distributions and interval types
    test_distributions = [
        (Normal(0, 1), 0.5),           # Regular interval
        (Gamma(2, 1), [0.0, 1.0, 3.0, 6.0]),  # Arbitrary intervals
        (Exponential(2), 1.0),         # Regular interval
        (Weibull(1.5, 2), [0.0, 0.5, 2.0]),   # Arbitrary intervals
        (truncated(Normal(0, 1), -2, 2), 0.25),  # Truncated underlying dist
    ]

    for (dist, intervals) in test_distributions
        interval_type = isa(intervals, AbstractVector) ? "arbitrary" : "regular"
        @testset "$(typeof(dist)) - $(interval_type) intervals" begin
            ic = interval_censored(dist, intervals)

            # Test a range of values
            if isa(intervals, AbstractVector)
                test_range = range(
                    minimum(intervals) - 1, maximum(intervals) + 1, length = 10
                )
            else
                test_range = range(-3, 10, length = 10)
            end

            for x in test_range
                logpdf_val = logpdf(ic, x)
                @test !isnan(logpdf_val)
                @test isfinite(logpdf_val) || logpdf_val == -Inf
                @test logpdf_val <= 0.0

                # Test consistency with insupport
                if !insupport(dist, x)
                    # If underlying distribution doesn't support x, logpdf
                    # should be -Inf
                    @test logpdf_val == -Inf
                end
            end
        end
    end
end

@testitem "Test IntervalCensored logpdf boundary conditions" begin
    using Distributions

    # Test precise boundary handling
    d = Normal(0, 1)
    intervals = [-2.0, 0.0, 2.0]
    ic = interval_censored(d, intervals)

    # Test values exactly at boundaries
    @test logpdf(ic, -2.0) > -Inf  # Lower boundary of first interval
    @test logpdf(ic, 0.0) > -Inf   # Boundary between intervals
    # Upper tail sits on the last boundary
    @test logpdf(ic, 2.0) ≈ logccdf(d, 2.0)

    # Test values just inside/outside boundaries
    ε = 1.0e-12
    @test logpdf(ic, -2.0 + ε) > -Inf  # Just inside first interval
    @test logpdf(ic, -2.0 - ε) == -Inf # Just outside first interval
    @test logpdf(ic, 2.0 - ε) > -Inf   # Just inside last interval
    @test logpdf(ic, 2.0 + ε) ≈ logccdf(d, 2.0)  # Upper tail atom

    # Test with regular intervals at boundaries
    ic_reg = interval_censored(d, 1.0)

    # Values at multiples of interval should work
    boundary_vals = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    for x in boundary_vals
        logpdf_val = logpdf(ic_reg, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
    end
end

@testitem "Test vectorised PDF methods - performance benchmark" begin
    using ConvolvedDistributions: NumericSolver
    using Distributions
    using BenchmarkTools

    # PrimaryCensored has an expensive CDF (numerical
    # integration), so boundary caching provides real speedup
    # We force numerical integration here to ensure the CDF is expensive enough
    # for the caching overhead to be worthwhile in this benchmark.
    d = primary_censored(
        LogNormal(1.0, 0.5), Uniform(0, 1);
        method = NumericSolver()
    )
    ic_regular = interval_censored(d, 1.0)
    ic_arbitrary = interval_censored(
        d, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    )

    # Many duplicates maximise boundary caching benefit
    n = 50
    x_regular = repeat(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], n
    )
    x_arbitrary = vcat(
        fill(1.0, n), fill(3.0, n), fill(5.0, n),
        fill(7.0, n), fill(9.0, n)
    )

    # Warmup both code paths before benchmarking
    pdf.(ic_regular, x_regular)
    pdf(ic_regular, x_regular)
    pdf.(ic_arbitrary, x_arbitrary)
    pdf(ic_arbitrary, x_arbitrary)

    # Test regular intervals
    time_broadcast_reg = @belapsed pdf.($ic_regular, $x_regular)
    time_vectorised_reg = @belapsed pdf(
        $ic_regular, $x_regular
    )
    speedup_regular = time_broadcast_reg / time_vectorised_reg
    @info "Regular intervals speedup:" *
        " $(round(speedup_regular, digits = 1))x" *
        " (vectorised=" *
        "$(round(time_vectorised_reg * 1000, digits = 3)) ms" *
        " vs broadcast=" *
        "$(round(time_broadcast_reg * 1000, digits = 3)) ms)"
    @test speedup_regular > 1.0

    # Test arbitrary intervals
    time_broadcast_arb = @belapsed pdf.(
        $ic_arbitrary, $x_arbitrary
    )
    time_vectorised_arb = @belapsed pdf(
        $ic_arbitrary, $x_arbitrary
    )
    speedup_arbitrary = time_broadcast_arb / time_vectorised_arb
    @info "Arbitrary intervals speedup:" *
        " $(round(speedup_arbitrary, digits = 1))x" *
        " (vectorised=" *
        "$(round(time_vectorised_arb * 1000, digits = 3)) ms" *
        " vs broadcast=" *
        "$(round(time_broadcast_arb * 1000, digits = 3)) ms)"
    @test speedup_arbitrary > 1.0

    # Test correctness for both approaches
    @test pdf(ic_regular, x_regular) ≈ pdf.(ic_regular, x_regular)
    @test pdf(ic_arbitrary, x_arbitrary) ≈ pdf.(ic_arbitrary, x_arbitrary)
end

@testitem "vectorised PDF methods: edge cases and boundary conditions" begin
    using Distributions

    d = Normal(0.0, 1.0)

    # Test with regular intervals at boundaries
    ic_regular = interval_censored(d, 1.0)

    # Boundary values exactly at interval edges
    x_boundaries = [-2.0, -1.0, 0.0, 1.0, 2.0]

    pdf_broadcast = pdf.(ic_regular, x_boundaries)
    pdf_vectorised = pdf(ic_regular, x_boundaries)
    logpdf_broadcast = logpdf.(ic_regular, x_boundaries)
    logpdf_vectorised = logpdf(ic_regular, x_boundaries)

    @test pdf_vectorised ≈ pdf_broadcast
    @test logpdf_vectorised ≈ logpdf_broadcast
    @test all(isfinite.(pdf_vectorised))
    @test all(x -> isfinite(x) || x == -Inf, logpdf_vectorised)

    # Test with arbitrary intervals and boundary conditions
    intervals = [-3.0, -1.0, 1.0, 3.0]
    ic_arbitrary = interval_censored(d, intervals)

    # Values at exact boundaries and outside intervals
    x_edge_cases = [-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0]

    pdf_broadcast_edge = pdf.(ic_arbitrary, x_edge_cases)
    pdf_vectorised_edge = pdf(ic_arbitrary, x_edge_cases)
    logpdf_broadcast_edge = logpdf.(ic_arbitrary, x_edge_cases)
    logpdf_vectorised_edge = logpdf(ic_arbitrary, x_edge_cases)

    @test pdf_vectorised_edge ≈ pdf_broadcast_edge
    @test logpdf_vectorised_edge ≈ logpdf_broadcast_edge

    # Below the first boundary there is no atom; at or above the last boundary
    # the upper tail sits on it.
    @test pdf_vectorised_edge[1] ≈ 0.0  # -5.0 below the first boundary
    # upper tail atom
    @test pdf_vectorised_edge[end] ≈ pdf(ic_arbitrary, intervals[end])
    @test logpdf_vectorised_edge[1] == -Inf  # -5.0 below the first boundary
    @test isfinite(logpdf_vectorised_edge[end])

    # Test with extreme distribution parameters
    extreme_d = Normal(1.0e6, 1.0e-3)  # Very concentrated distribution
    ic_extreme = interval_censored(extreme_d, 1.0)

    x_extreme = [1.0e6 - 1, 1.0e6, 1.0e6 + 1]

    pdf_broadcast_extreme = pdf.(ic_extreme, x_extreme)
    pdf_vectorised_extreme = pdf(ic_extreme, x_extreme)

    @test pdf_vectorised_extreme ≈ pdf_broadcast_extreme
    @test all(isfinite.(pdf_vectorised_extreme))
end

@testitem "Test vectorised PDF helper functions" begin
    using Distributions

    d = Normal(3.0, 1.0)

    # Test _collect_unique_boundaries for regular intervals
    ic_regular = interval_censored(d, 0.5)
    x_regular = [2.0, 2.3, 2.7, 3.0, 3.2]

    boundaries_regular = CensoredDistributions._collect_unique_boundaries(
        ic_regular, x_regular
    )

    @test issorted(boundaries_regular)
    # All unique
    @test length(unique(boundaries_regular)) == length(boundaries_regular)
    @test 2.0 in boundaries_regular  # Lower bound for 2.0-2.5 interval
    @test 2.5 in boundaries_regular  # Upper bound for 2.0-2.5 interval
    @test 3.0 in boundaries_regular  # Lower bound for 3.0-3.5 interval
    @test 3.5 in boundaries_regular  # Upper bound for 3.0-3.5 interval

    # Test _collect_unique_boundaries for arbitrary intervals
    intervals = [0.0, 2.0, 5.0, 8.0]
    ic_arbitrary = interval_censored(d, intervals)
    x_arbitrary = [1.0, 3.0, 6.0, 9.0]  # One in each interval, one outside

    boundaries_arbitrary = CensoredDistributions._collect_unique_boundaries(
        ic_arbitrary, x_arbitrary
    )

    @test issorted(boundaries_arbitrary)
    @test length(unique(boundaries_arbitrary)) == length(boundaries_arbitrary)
    # 1.0 is in [0,2), which carries the lower tail
    @test -Inf in boundaries_arbitrary
    # For value 1.0 in [0,2) and value 3.0 in [2,5)
    @test 2.0 in boundaries_arbitrary
    # For value 3.0 in [2,5) and value 6.0 in [5,8)
    @test 5.0 in boundaries_arbitrary
    @test 8.0 in boundaries_arbitrary  # For value 6.0 in [5,8)

    # Test _compute_pdfs_with_cache with the parallel sorted-boundary /
    # cdf-value arrays.
    cdf_values_regular = CensoredDistributions._compute_boundary_cdfs(
        ic_regular, boundaries_regular
    )

    pdfs_cached = CensoredDistributions._compute_pdfs_with_cache(
        ic_regular, x_regular, boundaries_regular, cdf_values_regular
    )
    pdfs_direct = pdf.(ic_regular, x_regular)

    @test pdfs_cached ≈ pdfs_direct
    @test length(pdfs_cached) == length(x_regular)
    @test all(pdfs_cached .≥ 0.0)

    # Test type promotion in helper functions
    x_int = [2, 3, 4]  # Integer array
    boundaries_promoted = CensoredDistributions._collect_unique_boundaries(
        ic_regular, x_int
    )
    # Should be Float64
    @test eltype(boundaries_promoted) == promote_type(Int, Float64)
end

@testitem "Test quantile - regular intervals" begin
    using Distributions

    d = interval_censored(Normal(0, 1), 1.0)

    # Test quantiles land on interval boundaries (multiples of 1.0)
    quantiles = [quantile(d, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]]
    @test all(q -> q % 1.0 ≈ 0.0, quantiles)  # All multiples of interval width
    @test all(diff(quantiles) .≥ 0)  # Monotonic

    # Test step function property: quantile should find the best available
    # interval boundary For step functions, cdf(quantile(p)) may be < p when p
    # doesn't align with jump points
    for (p, q) in zip([0.1, 0.25, 0.5, 0.75, 0.9], quantiles)
        cdf_val = cdf(d, q)

        # The quantile should be an interval boundary
        @test q % 1.0 ≈ 0.0

        # For step functions: either cdf(q) ≥ p, or q is the rightmost boundary
        # with cdf(q) < p This is the correct mathematical property for
        # discrete/step function quantiles
        if cdf_val < p
            # If cdf(q) < p, then q+1 should give cdf ≥ p (or be outside
            # support)
            next_boundary = q + 1.0
            if next_boundary ≤ maximum(d)
                @test cdf(d, next_boundary) ≥ p
            end
        end
    end
end

@testitem "Test quantile - arbitrary intervals" begin
    using Distributions

    boundaries = [0.0, 2.0, 5.0, 8.0]
    d = interval_censored(Normal(4, 2), boundaries)

    # Test quantiles land on boundary values
    quantiles = [quantile(d, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]]
    # Should be boundary values (including last boundary)
    @test all(q -> q in boundaries, quantiles)
    @test all(diff(quantiles) .≥ 0)  # Monotonic

    # Test step function property: quantile should find the best available
    # boundary
    for (p, q) in zip([0.1, 0.25, 0.5, 0.75, 0.9], quantiles)
        cdf_val = cdf(d, q)

        # The quantile should be a boundary value
        @test q in boundaries

        # For step functions: either cdf(q) ≥ p, or q is the rightmost boundary
        # with cdf(q) < p
        if cdf_val < p
            # Find the next boundary after q
            q_idx = findfirst(==(q), boundaries)
            if q_idx < length(boundaries)
                next_boundary = boundaries[q_idx + 1]
                @test cdf(d, next_boundary) ≥ p
            end
        end
    end
end

@testitem "Test quantile bounds checking" begin
    using Distributions

    # Test bounds checking for regular intervals
    d_reg = interval_censored(Normal(0, 1), 1.0)

    # Test boundary cases work
    @test quantile(d_reg, 0.0) == minimum(d_reg)
    @test quantile(d_reg, 1.0) == maximum(d_reg)

    # Test invalid probability values throw ArgumentError
    @test_throws ArgumentError quantile(d_reg, -0.1)
    @test_throws ArgumentError quantile(d_reg, 1.1)
    @test_throws ArgumentError quantile(d_reg, NaN)

    # Test bounds checking for arbitrary intervals
    boundaries = [0.0, 2.0, 5.0, 8.0]
    d_arb = interval_censored(Normal(4, 2), boundaries)

    # Test boundary cases work
    @test quantile(d_arb, 0.0) == minimum(d_arb)
    @test quantile(d_arb, 1.0) == maximum(d_arb)

    # Test invalid probability values throw ArgumentError
    @test_throws ArgumentError quantile(d_arb, -0.1)
    @test_throws ArgumentError quantile(d_arb, 1.1)
    @test_throws ArgumentError quantile(d_arb, NaN)
end

@testitem "IntervalCensored quantile inverts the step CDF without bias" begin
    using Distributions, Statistics

    d = double_interval_censored(
        LogNormal(-0.1, 0.8), Uniform(0.0, 1.0); interval = 1.0
    )
    # The step CDF jumps from cdf(d, 0) to cdf(d, 1) at the bin starting at 1;
    # a p in the upper half of that range still belongs to bin 1.
    p_hi = cdf(d, 0.0) + 0.9 * (cdf(d, 1.0) - cdf(d, 0.0))
    @test quantile(d, p_hi) == 1.0

    # Quantiles are the continuous quantile floored to its interval, as `rand`
    # maps draws, so their mean over a uniform grid matches the discretised
    # inverse CDF rather than sitting half a bin above it.
    u = range(1.0e-4, 1 - 1.0e-4; length = 2000)
    qs = quantile.(Ref(d), u)
    @test qs == floor.(quantile.(Ref(get_dist(d)), u))
    @test mean(qs) ≈ mean(floor.(quantile.(Ref(get_dist(d)), u))) atol = 1.0e-12

    # The step-CDF quantile property: cdf(q - w) <= p <= cdf(q).
    for p in (0.05, 0.3, 0.5, 0.7, 0.95)
        q = quantile(d, p)
        @test cdf(d, q - 1.0) <= p
        @test cdf(d, q) >= p
    end

    # Arbitrary boundaries map to the lower boundary of the containing interval.
    b = [0.0, 2.0, 5.0, 8.0]
    ic = interval_censored(Normal(4, 2), b)
    for p in (0.1, 0.5, 0.9)
        x = quantile(Normal(4, 2), p)
        @test quantile(ic, p) == b[searchsortedlast(b, x)]
    end
end

@testitem "Batched boundary CDFs match the scalar evaluations" begin
    using Distributions
    using ConvolvedDistributions: NumericSolver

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
        @test isequal(
            CensoredDistributions._batched_cdf(dist, xs),
            [CensoredDistributions._cdf_ad_safe(dist, x) for x in xs]
        )
        @test isequal(
            CensoredDistributions._batched_ccdf(dist, xs),
            [CensoredDistributions._ccdf_ad_safe(dist, x) for x in xs]
        )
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
        @test isequal(cdf(d, xs), [cdf(d, x) for x in xs])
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
    # Arbitrary boundaries keep the mass outside them at the ends.
    d = Poisson(9.0)
    ic = interval_censored(d, [5, 9, 12])
    @test pdf(ic, [5, 9, 12]) ≈ [mass(d, 0, 9), mass(d, 9, 12), ccdf(d, 11)]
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
    for d in (Dirac(4.5), Poisson(3.0) + 0.5)
        @test_throws ArgumentError primary_censored(d, Uniform(0, 1))
    end
    # A count law has an exact route.
    pc = primary_censored(Poisson(3.0), Uniform(0, 1))
    ref = sum(cdf(Poisson(3.0), 4.7 - u) for u in 0.0005:0.001:1) / 1000
    @test cdf(pc, 4.7) ≈ ref atol = 1.0e-3
end

@testitem "Integer interval boundaries score in batches" begin
    using Distributions

    d = interval_censored(Normal(3, 2), [0, 2, 5])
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
    @test all(isapprox.(pdf.(d, ys), exact; rtol = 1.0e-10))
    @test all(isapprox.(pdf(d, ys), exact; rtol = 1.0e-10))
    @test all(isapprox.(logpdf(d, ys), log.(exact); atol = 1.0e-10))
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
            @test pdf(d, s) ≈ exact(law, s:(s + 6)) rtol = 1.0e-9
            @test pdf(d, [s])[1] ≈ exact(law, s:(s + 6)) rtol = 1.0e-9
        end
    end
    # Boundaries that do not start at zero, with a gap below.
    d = interval_censored(Poisson(9.0), [4, 6, 11, 20])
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
        @test f(d, x) == f.(d, x)
        @test eltype(f(d, x)) == Float64
    end
end
