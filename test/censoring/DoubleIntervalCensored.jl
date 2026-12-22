@testitem "double_interval_censored structure: primary only" begin
    using Distributions

    # Test case 1: Primary censoring only
    delay_dist = LogNormal(1.5, 0.75)
    primary_event_dist = Uniform(0, 1)

    # Manual approach
    manual_dist = primary_censored(delay_dist, primary_event_dist)

    # Convenience function approach
    convenience_dist = double_interval_censored(delay_dist, primary_event_dist)

    # Test they produce same type and structure
    @test typeof(manual_dist) == typeof(convenience_dist)
    @test params(manual_dist) == params(convenience_dist)
end

@testitem "double_interval_censored structure: truncation" begin
    using Distributions

    # Test case 2: Primary censoring + truncation
    delay_dist = LogNormal(1.5, 0.75)
    primary_event_dist = Uniform(0, 1)
    upper_bound = 10.0

    # Manual approach
    manual_dist = primary_censored(delay_dist, primary_event_dist) |>
        d -> truncated(d; upper = upper_bound)

    # Convenience function approach
    convenience_dist = double_interval_censored(
        delay_dist, primary_event_dist; upper = upper_bound
    )

    # Test they produce same type
    @test typeof(manual_dist) == typeof(convenience_dist)

    # Test bounds are the same
    @test maximum(manual_dist) == maximum(convenience_dist)
    @test minimum(manual_dist) == minimum(convenience_dist)
end

@testitem "double_interval_censored structure: interval censoring" begin
    using Distributions

    # Test case 3: Primary censoring + interval censoring
    delay_dist = LogNormal(1.5, 0.75)
    primary_event_dist = Uniform(0, 1)
    interval_width = 1.0

    # Manual approach
    manual_dist = primary_censored(delay_dist, primary_event_dist) |>
        d -> interval_censored(d, interval_width)

    # Convenience function approach
    convenience_dist = double_interval_censored(
        delay_dist, primary_event_dist; interval = interval_width
    )

    # Test they produce same type
    @test typeof(manual_dist) == typeof(convenience_dist)
end

@testitem "double_interval_censored structure: full pipeline" begin
    using Distributions

    # Test case 4: Full pipeline - Primary censoring + truncation + interval
    # censoring
    delay_dist = LogNormal(1.5, 0.75)
    primary_event_dist = Uniform(0, 1)
    upper_bound = 10.0
    interval_width = 1.0

    # Manual approach (ensuring correct order: primary -> truncation -> interval
    # censoring)
    manual_dist = primary_censored(delay_dist, primary_event_dist) |>
        d -> truncated(d; upper = upper_bound) |>
        d -> interval_censored(d, interval_width)

    # Convenience function approach
    convenience_dist = double_interval_censored(
        delay_dist, primary_event_dist;
        upper = upper_bound, interval = interval_width
    )

    # Test they produce same type
    @test typeof(manual_dist) == typeof(convenience_dist)
end

@testitem "Test double_interval_censored with both bounds" begin
    using Distributions

    # Test case 5: With both lower and upper bounds
    delay_dist = LogNormal(1.5, 0.75)
    primary_event_dist = Uniform(0, 1)
    lower_bound = 2.0
    upper_bound = 8.0

    # Manual approach
    manual_dist = primary_censored(delay_dist, primary_event_dist) |>
        d -> truncated(d, lower_bound, upper_bound)

    # Convenience function approach
    convenience_dist = double_interval_censored(
        delay_dist, primary_event_dist; lower = lower_bound, upper = upper_bound
    )

    # Test they produce same type and bounds
    @test typeof(manual_dist) == typeof(convenience_dist)
    @test minimum(manual_dist) == minimum(convenience_dist) == lower_bound
    @test maximum(manual_dist) == maximum(convenience_dist) == upper_bound
end

@testitem "Test double_interval_censored return types" begin
    using Distributions

    # Test that function returns expected types for different combinations
    gamma_dist = Gamma(2, 1)
    uniform_primary = Uniform(0, 1)

    # Primary only -> PrimaryCensored
    @test isa(
        double_interval_censored(gamma_dist, uniform_primary),
        CensoredDistributions.PrimaryCensored
    )

    # Primary + truncation -> Truncated{PrimaryCensored}
    @test isa(
        double_interval_censored(gamma_dist, uniform_primary; upper = 5),
        Truncated
    )

    # Primary + interval censoring -> IntervalCensored{PrimaryCensored}
    @test isa(
        double_interval_censored(gamma_dist, uniform_primary; interval = 0.5),
        CensoredDistributions.IntervalCensored
    )

    # Full pipeline -> IntervalCensored{Truncated{PrimaryCensored}}
    full_dist = double_interval_censored(
        gamma_dist, uniform_primary; upper = 5, interval = 0.5
    )
    @test isa(full_dist, CensoredDistributions.IntervalCensored)
end

@testitem "Test double_interval_censored with nothing parameters" begin
    using Distributions

    # Test with nothing values (should be equivalent to not providing the
    # argument)
    gamma_dist = Gamma(2, 1)
    uniform_primary = Uniform(0, 1)

    dist1 = double_interval_censored(gamma_dist, uniform_primary)
    dist2 = double_interval_censored(
        gamma_dist, uniform_primary;
        lower = nothing, upper = nothing, interval = nothing
    )

    @test typeof(dist1) == typeof(dist2)
    @test params(dist1) == params(dist2)
end

@testitem "Test DoubleIntervalCensored logpdf edge cases - primary only" begin
    using Distributions

    # Test primary censoring only (no interval censoring or truncation)
    delay_dist = Gamma(2.0, 1.0)
    primary_event_dist = Uniform(0, 1)

    d = double_interval_censored(delay_dist, primary_event_dist)

    # This should behave like PrimaryCensored
    @test d isa CensoredDistributions.PrimaryCensored

    # Test out-of-support values return -Inf
    @test logpdf(d, -1.0) == -Inf  # Negative value (outside support)
    @test logpdf(d, -100.0) == -Inf  # Large negative value

    # Test extreme input values
    @test !isnan(logpdf(d, 1.0e-15))  # Very small positive value
    @test !isnan(logpdf(d, 1.0e15))   # Very large value

    # Test values in support
    test_values = [0.1, 0.5, 1.0, 2.0, 5.0]
    for x in test_values
        if insupport(d, x)
            logpdf_val = logpdf(d, x)
            @test !isnan(logpdf_val)
            @test isfinite(logpdf_val) || logpdf_val == -Inf
            @test logpdf_val <= 0.0
        end
    end

    # Test special values
    @test logpdf(d, NaN) == -Inf || isnan(logpdf(d, NaN))
    @test logpdf(d, Inf) == -Inf
    @test logpdf(d, -Inf) == -Inf
end

@testitem "DoubleIntervalCensored logpdf edge cases: truncation" begin
    using Distributions

    # Test primary censoring + truncation
    delay_dist = LogNormal(1.0, 0.5)
    primary_event_dist = Uniform(0, 1)
    upper_bound = 10.0

    d = double_interval_censored(
        delay_dist, primary_event_dist; upper = upper_bound
    )

    # This should be a Truncated{PrimaryCensored}
    @test d isa Truncated

    # Test values outside truncated support return -Inf
    @test logpdf(d, 15.0) == -Inf  # Above truncation bound
    @test logpdf(d, -1.0) == -Inf  # Below minimum (negative)

    # Test values within truncated support
    test_values = [0.5, 2.0, 5.0, 8.0]
    for x in test_values
        if insupport(d, x)
            logpdf_val = logpdf(d, x)
            @test !isnan(logpdf_val)
            @test isfinite(logpdf_val) || logpdf_val == -Inf
            @test logpdf_val <= 0.0
        end
    end

    # Test boundary values
    @test !isnan(logpdf(d, upper_bound))  # At upper bound
    min_val = minimum(d)
    if isfinite(min_val)
        @test !isnan(logpdf(d, min_val))  # At lower bound
    end

    # Test extreme values
    @test !isnan(logpdf(d, 1.0e-10))  # Very small positive
    @test logpdf(d, 100.0) == -Inf  # Well above truncation
end

@testitem "DoubleIntervalCensored logpdf edge cases: interval censoring" begin
    using Distributions

    # Test primary censoring + interval censoring
    delay_dist = Exponential(1.0)
    primary_event_dist = Uniform(0, 1)
    interval_width = 0.5

    d = double_interval_censored(
        delay_dist, primary_event_dist; interval = interval_width
    )

    # This should be IntervalCensored{PrimaryCensored}
    @test d isa CensoredDistributions.IntervalCensored

    # Test values outside support
    @test logpdf(d, -5.0) == -Inf  # Negative value
    @test logpdf(d, -1.0) == -Inf  # Negative value

    # Test that values are discretized to interval boundaries
    # For interval_width = 0.5, values should be at 0.0, 0.5, 1.0, 1.5, etc.
    @test logpdf(d, 0.3) == logpdf(d, 0.0)  # Should be discretized to 0.0
    @test logpdf(d, 0.7) == logpdf(d, 0.5)  # Should be discretized to 0.5
    @test logpdf(d, 1.2) == logpdf(d, 1.0)  # Should be discretized to 1.0

    # Test boundary values
    boundary_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    for x in boundary_vals
        logpdf_val = logpdf(d, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
        @test logpdf_val <= 0.0
    end

    # Test extreme values
    @test !isnan(logpdf(d, 1.0e10))   # Very large value
    @test !isnan(logpdf(d, 1.0e-15))  # Very small positive value
end

@testitem "Test DoubleIntervalCensored logpdf edge cases - full pipeline" begin
    using Distributions

    # Test primary censoring + truncation + interval censoring
    delay_dist = Gamma(3.0, 0.5)
    primary_event_dist = Uniform(0, 2)
    lower_bound = 1.0
    upper_bound = 8.0
    interval_width = 0.25

    d = double_interval_censored(
        delay_dist, primary_event_dist;
        lower = lower_bound, upper = upper_bound,
        interval = interval_width
    )

    # This should be IntervalCensored{Truncated{PrimaryCensored}}
    @test d isa CensoredDistributions.IntervalCensored

    # Test values outside truncated bounds
    @test logpdf(d, 0.5) == -Inf   # Below lower bound
    @test logpdf(d, 10.0) == -Inf  # Above upper bound
    @test logpdf(d, -1.0) == -Inf  # Negative value

    # Test values within bounds but check discretization
    # Values should be discretized to multiples of 0.25
    @test logpdf(d, 2.1) == logpdf(d, 2.0)    # Should discretize to 2.0
    @test logpdf(d, 3.37) == logpdf(d, 3.25)  # Should discretize to 3.25
    @test logpdf(d, 5.9) == logpdf(d, 5.75)   # Should discretize to 5.75

    # Test boundary values
    @test !isnan(logpdf(d, lower_bound))   # At lower bound
    @test !isnan(logpdf(d, upper_bound))   # At upper bound

    # Test regular interval boundaries within bounds
    interval_boundaries = [
        1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.75, 8.0,
    ]
    for x in interval_boundaries
        if lower_bound <= x <= upper_bound
            logpdf_val = logpdf(d, x)
            @test !isnan(logpdf_val)
            @test isfinite(logpdf_val) || logpdf_val == -Inf
            @test logpdf_val <= 0.0
        end
    end

    # Test consistency with manual construction
    manual_d = primary_censored(delay_dist, primary_event_dist) |>
        d_temp -> truncated(d_temp, lower_bound, upper_bound) |>
        d_temp2 -> interval_censored(d_temp2, interval_width)

    # Should give same logpdf values
    test_vals = [1.0, 2.5, 4.0, 6.25, 8.0]
    for x in test_vals
        @test logpdf(d, x) ≈ logpdf(manual_d, x) rtol = 1.0e-12
    end
end

@testitem "Test DoubleIntervalCensored logpdf with arbitrary intervals" begin
    using Distributions

    # Test with arbitrary interval boundaries
    delay_dist = Weibull(2.0, 1.5)
    primary_event_dist = Uniform(0, 0.5)
    intervals = [0.0, 1.0, 2.5, 5.0, 10.0]

    # Manually compose: primary censoring -> interval censoring with arbitrary
    # boundaries
    primary_censored_dist = primary_censored(delay_dist, primary_event_dist)
    d = interval_censored(primary_censored_dist, intervals)

    # The mass at or above the last boundary sits on the last boundary
    tail_mass = logccdf(primary_censored_dist, 10.0)
    @test isfinite(tail_mass)

    # Test values outside interval boundaries
    @test logpdf(d, -2.0) == -Inf   # Before first interval
    @test logpdf(d, 15.0) ≈ tail_mass   # After last interval

    # Test values at interval boundaries
    @test logpdf(d, 0.0) > -Inf     # At first boundary (has mass)
    @test logpdf(d, 1.0) > -Inf     # At second boundary (has mass)
    @test logpdf(d, 2.5) > -Inf     # At third boundary (has mass)
    @test logpdf(d, 5.0) > -Inf     # At fourth boundary (has mass)
    @test logpdf(d, 10.0) ≈ tail_mass   # At last boundary

    # Test values within intervals map to lower bounds
    @test logpdf(d, 0.7) == logpdf(d, 0.0)    # In [0, 1), maps to 0
    @test logpdf(d, 1.8) == logpdf(d, 1.0)    # In [1, 2.5), maps to 1
    @test logpdf(d, 3.2) == logpdf(d, 2.5)    # In [2.5, 5), maps to 2.5
    @test logpdf(d, 7.5) == logpdf(d, 5.0)    # In [5, 10), maps to 5

    # Test special values
    @test logpdf(d, NaN) == -Inf || isnan(logpdf(d, NaN))
    @test logpdf(d, Inf) ≈ tail_mass
    @test logpdf(d, -Inf) == -Inf
end

@testitem "DoubleIntervalCensored logpdf consistency across setups" begin
    using Distributions

    # Test that different ways of creating similar distributions give consistent
    # results
    base_dist = LogNormal(0.5, 1.0)
    primary = Uniform(0, 1)

    @testset "Configuration comparisons" begin
        # Configuration 1: Just primary censoring
        d1 = double_interval_censored(base_dist, primary)

        # Configuration 2: Primary + very large truncation (should be similar to
        # d1)
        d2 = double_interval_censored(base_dist, primary; upper = 1.0e6)

        # Configuration 3: Primary + very fine interval censoring (should
        # approximate d1)
        d3 = double_interval_censored(base_dist, primary; interval = 1.0e-6)

        @testset "Config 1 vs Config 2 (large truncation)" begin
            # Check that they give similar results for values well within
            # support
            test_vals = [0.5, 1.0, 2.0, 3.0]
            for x in test_vals
                logpdf1 = logpdf(d1, x)
                logpdf2 = logpdf(d2, x)

                # All should be finite and reasonable
                @test isfinite(logpdf1) || logpdf1 == -Inf
                @test isfinite(logpdf2) || logpdf2 == -Inf

                # d1 and d2 should be very similar (large upper bound shouldn't
                # matter)
                if isfinite(logpdf1) && isfinite(logpdf2)
                    @test logpdf1 ≈ logpdf2 rtol = 1.0e-10
                end
            end
        end

        @testset "Config 3 (fine discretization) - basic properties" begin
            # Test that d3 (fine discretization) behaves as expected
            test_vals = [0.5, 1.0, 2.0, 3.0]
            for x in test_vals
                logpdf3 = logpdf(d3, x)

                # Should be finite and reasonable
                @test isfinite(logpdf3) || logpdf3 == -Inf
                if isfinite(logpdf3)
                    @test logpdf3 <= 0.0  # Log probability should be ≤ 0
                end

                # Test that discretization is working (values should map to
                # nearest grid point) For interval = 1e-6, the discretization
                # effect should be minimal
                if insupport(d3, x)
                    @test !isnan(logpdf3)
                end
            end

            # Note: d1 (continuous) and d3 (discretized) represent fundamentally
            # different distributions, so direct comparison is not
            # mathematically meaningful. d1 is a continuous distribution while
            # d3 is discretized to a fine grid.
        end
    end
end

@testitem "DoubleIntervalCensored logpdf error handling and edge cases" begin
    using Distributions

    # Test with edge case parameters that might cause numerical issues
    # Very narrow support
    problematic_dist = truncated(Exponential(1.0e-10), 0.0, 2.0e-10)
    tiny_primary = Uniform(0, 1.0e-12)  # Very small primary event window

    d = double_interval_censored(
        problematic_dist, tiny_primary; interval = 1.0e-15
    )

    # These should not throw errors, even if they might return -Inf
    problematic_vals = [0.0, 1.0e-15, -1.0e-15, 1.0e-12, -1.0e-12]
    for x in problematic_vals
        logpdf_val = logpdf(d, x)
        @test !isnan(logpdf_val)  # Should never be NaN
        @test isfinite(logpdf_val) || logpdf_val == -Inf
    end

    # Test with mismatched scales
    large_dist = Exponential(1.0e-3)  # Small rate, large scale distribution
    small_primary = Uniform(0, 1.0e-6)  # Very small primary event
    large_interval = 1.0e4  # Large interval

    d_mismatch = double_interval_censored(
        large_dist, small_primary; interval = large_interval
    )

    # Should handle scale mismatches gracefully
    mixed_vals = [0.0, 1.0e3, 1.0e6, 1.0e9]
    for x in mixed_vals
        logpdf_val = logpdf(d_mismatch, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
    end
end

@testitem "DoubleIntervalCensored with ExponentiallyTilted: basic" begin
    using Distributions

    # Test basic integration with ExponentiallyTilted as primary event
    delay_dist = LogNormal(1.0, 0.5)
    primary_event = ExponentiallyTilted(0.0, 2.0, 1.0)

    # Test primary censoring only
    d1 = double_interval_censored(delay_dist, primary_event)
    @test typeof(d1) <: CensoredDistributions.PrimaryCensored

    # Test basic functionality
    @test isfinite(pdf(d1, 1.0)) && pdf(d1, 1.0) ≥ 0
    @test 0.0 ≤ cdf(d1, 1.0) ≤ 1.0
    @test isfinite(rand(d1))
end

@testitem "DoubleIntervalCensored with ExponentiallyTilted: truncation" begin
    using Distributions

    # Test ExponentiallyTilted with truncation
    delay_dist = Gamma(2.0, 1.5)
    primary_event = ExponentiallyTilted(0.0, 1.5, -0.8)  # Decay scenario

    d2 = double_interval_censored(delay_dist, primary_event; upper = 8.0)

    @test typeof(d2) <: Distributions.Truncated
    @test maximum(d2) == 8.0
    @test isfinite(pdf(d2, 2.0)) && pdf(d2, 2.0) ≥ 0
    @test 0.0 ≤ cdf(d2, 2.0) ≤ 1.0
end

@testitem "DoubleIntervalCensored, ExponentiallyTilted: growth vs decay" begin
    using Distributions

    # Test that growth and decay scenarios produce different results
    delay_dist = Exponential(1.0)

    # Growth scenario (r > 0)
    growth_primary = ExponentiallyTilted(0.0, 2.0, 1.5)
    d_growth = double_interval_censored(delay_dist, growth_primary)

    # Decay scenario (r < 0)
    decay_primary = ExponentiallyTilted(0.0, 2.0, -1.5)
    d_decay = double_interval_censored(delay_dist, decay_primary)

    # Should produce different results
    test_point = 1.0
    pdf_growth = pdf(d_growth, test_point)
    pdf_decay = pdf(d_decay, test_point)

    @test isfinite(pdf_growth) && pdf_growth > 0
    @test isfinite(pdf_decay) && pdf_decay > 0
    @test pdf_growth ≠ pdf_decay  # Should be different
end

@testitem "Test quantile with truncation" begin
    using Distributions

    # Test truncation boundary handling
    d = double_interval_censored(Gamma(2.0, 1.0), Uniform(0, 1); upper = 10.0)

    # Test boundary cases (numerical optimization tolerance)
    @test quantile(d, 0.0) ≈ 0.0 atol = 1.0e-3
    @test quantile(d, 1.0) ≈ 10.0 atol = 1.0e-1

    # Test quantile within bounds
    q50 = quantile(d, 0.5)
    @test 0.0 ≤ q50 ≤ 10.0
    @test cdf(d, q50) ≈ 0.5 rtol = 1.0e-4
end

@testitem "Test quantile with interval censoring" begin
    using Distributions

    # Test interval censoring - quantiles should land on interval boundaries
    d = double_interval_censored(
        Exponential(1.0), Uniform(0, 1); interval = 1.0
    )

    quantiles = [quantile(d, p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]]
    @test all(q -> q % 1.0 ≈ 0.0, quantiles)  # All multiples of interval width
    @test all(diff(quantiles) .≥ 0)  # Monotonic

    # Test step function property: quantile should find the best available
    # interval boundary
    for (p, q) in zip([0.1, 0.25, 0.5, 0.75, 0.9], quantiles)
        cdf_val = cdf(d, q)

        # The quantile should be an interval boundary
        @test q % 1.0 ≈ 0.0

        # For step functions: either cdf(q) ≥ p, or q is the rightmost boundary
        # with cdf(q) < p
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

@testitem "Type stability at non-constant-folded call sites" begin
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver
    using Distributions, Test

    # The analytic-vs-numeric solver choice must be a
    # type-level decision so the return type stays concrete even when the
    # delay parameters arrive as runtime values (as in a Turing model). The
    # default resolves to a concrete `AnalyticalSolver` via dispatch, with no
    # reliance on constant-folding through the nested keyword call chain.
    build(
        shape,
        scale,
        nmax
    ) = double_interval_censored(
        Gamma(shape, scale), Uniform(0, 1); interval = 1.0, upper = float(nmax)
    )
    rt = only(Base.return_types(build, Tuple{Float64, Float64, Int}))
    @test isconcretetype(rt)

    # Passing a concrete solver method object is also concrete.
    build_num(
        shape,
        scale,
        nmax
    ) = double_interval_censored(
        Gamma(shape, scale), Uniform(0, 1); interval = 1.0, upper = float(nmax),
        method = NumericSolver()
    )
    rt_num = only(Base.return_types(build_num, Tuple{Float64, Float64, Int}))
    @test isconcretetype(rt_num)

    # `primary_censored` stays concrete at a non-folded call site too.
    build_pc(shape, scale) = primary_censored(
        Gamma(shape, scale), Uniform(0, 1)
    )
    rt_pc = only(Base.return_types(build_pc, Tuple{Float64, Float64}))
    @test isconcretetype(rt_pc)
end

@testitem "per-record truncation bounds score each record on its bound" begin
    using Distributions
    using Random: MersenneTwister
    delay = Gamma(2.0, 2.0)
    uppers = [12, 9, 10]
    x = [4, 6, 3]
    d = double_interval_censored(
        delay, Uniform(0, 1); upper = uppers, interval = 1
    )
    @test d isa MultivariateDistribution
    @test length(d) == 3
    per_record = [
        double_interval_censored(
            delay, Uniform(0, 1); upper = u, interval = 1
        ) for u in uppers
    ]
    @test logpdf(d, x) ≈ sum(logpdf.(per_record, x))
    @test pdf(d, x) ≈ prod(pdf.(per_record, x))
    # A record beyond its own bound scores -Inf, within another's it does not.
    @test logpdf(d, [4, 9, 3]) == -Inf
    @test isfinite(logpdf(d, [9, 4, 3]))

    # Draws respect each record's bound.
    draws = rand(MersenneTwister(1), d, 500)
    @test size(draws) == (3, 500)
    for i in 1:3
        @test all(draws[i, :] .< uppers[i])
    end

    # A scalar bound is shared; vector lower and upper pair by record.
    dl = double_interval_censored(
        delay, Uniform(0, 1); lower = [0.0, 1.0], upper = 10, interval = 1
    )
    @test logpdf(dl, [2, 2]) ≈
        logpdf(
        double_interval_censored(
            delay, Uniform(0, 1); lower = 0.0, upper = 10, interval = 1
        ),
        2
    ) +
        logpdf(
        double_interval_censored(
            delay, Uniform(0, 1); lower = 1.0, upper = 10, interval = 1
        ),
        2
    )
    db = double_interval_censored(
        delay, Uniform(0, 1); lower = [0.0, 1.0], upper = [8, 10]
    )
    @test logpdf(db, [2.5, 3.5]) ≈
        logpdf(truncated(primary_censored(delay, Uniform(0, 1)), 0.0, 8), 2.5) +
        logpdf(truncated(primary_censored(delay, Uniform(0, 1)), 1.0, 10), 3.5)
    @test_throws DimensionMismatch double_interval_censored(
        delay, Uniform(0, 1); lower = [0.0, 1.0], upper = [8, 9, 10]
    )

    # The scalar path is unchanged.
    scalar = double_interval_censored(
        delay, Uniform(0, 1); upper = 10, interval = 1
    )
    @test scalar isa UnivariateDistribution
end

@testitem "DoubleIntervalCensored far upper tail matches a reference" begin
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
    using ConvolvedDistributions: NumericSolver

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

@testitem "A truncation that keeps no mass makes every value impossible" begin
    using Distributions, Random

    # The delay is about 1000 days, so none of it is seen by day 10. The
    # last law has all its mass below the lower bound.
    pe = Uniform(0, 1)
    ys = [6.0, 7.0]
    ps = [0.2, 0.8]
    laws = (
        (Normal(1000, 1), nothing), (LogNormal(1000, 1), nothing),
        (Gamma(0.05, 1.0e-3), 5),
    )
    for (delay, lower) in laws
        for interval in (nothing, 1)
            d = double_interval_censored(delay, pe; lower, upper = 10, interval)
            @test logpdf(d, 7.0) == -Inf
            @test pdf(d, 7.0) == 0
            @test logpdf(PrimaryConditional(d, 0.5), 7.0) == -Inf
            @test logpdf(PrimaryConditional(d, ps), ys) == -Inf
            @test logpdf(latent(d), [0.5, 7.0]) == -Inf
            @test_throws ArgumentError rand(Xoshiro(1), d)
        end
        d = double_interval_censored(delay, pe; lower, upper = 10, interval = 1)
        @test logpdf(d, ys) == [-Inf, -Inf]
        @test pdf(d, ys) == [0, 0]
    end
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

@testitem "Truncation from below is accurate far into the tail" begin
    using Distributions

    # Survival and density of `Gamma(2, 3 / 2)` plus a uniform day, `x >= 1`.
    θ = big(3) / 2
    part(a) = θ * (2 + a / θ) * exp(-a / θ)
    sf(x) = part(big(x) - 1) - part(big(x))
    delay_sf(x) = (1 + x / θ) * exp(-x / θ)
    density(x) = delay_sf(big(x) - 1) - delay_sf(big(x))
    build(; kwargs...) = double_interval_censored(
        Gamma(2.0, 1.5), Uniform(0, 1); kwargs...
    )
    for lower in (2, 40, 60, 100, 900), upper in (nothing, lower + 7)
        kept = sf(lower) - (upper === nothing ? 0 : sf(upper))
        y = lower + 2
        d = build(; lower, upper)
        @test logpdf(d, y) ≈ log(density(y) / kept) rtol = 1.0e-9
        daily = build(; lower, upper, interval = 1)
        mass = log((sf(y) - sf(y + 1)) / kept)
        @test logpdf(daily, y) ≈ mass rtol = 1.0e-9
        @test logpdf(daily, [y])[1] ≈ mass rtol = 1.0e-9
        below = 1 - (sf(y + 1) - (upper === nothing ? 0 : sf(upper))) / kept
        @test cdf(daily, y) ≈ below rtol = 1.0e-9
        @test cdf(daily, [y])[1] ≈ below rtol = 1.0e-9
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
    @test all(isapprox.(pdf(d, days), exp.(daily); rtol = 1.0e-9))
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

@testitem "Truncated survival and log CDF near bounds far in the tail" begin
    using Distributions

    θ = big(3) / 2
    part(a) = θ * (2 + a / θ) * exp(-a / θ)
    sf(x) = part(big(x) - 1) - part(big(x))
    bounds = ((nothing, 40), (nothing, 60), (2, 60), (40, 60), (60, 100))
    for (lower, upper) in bounds
        d = double_interval_censored(
            Gamma(2.0, 1.5), Uniform(0, 1); lower, upper, interval = 1
        )
        top = sf(upper)
        bottom = lower === nothing ? big(1) : sf(lower)
        for x in (upper - 2, upper - 5, upper - 15)
            # The day before `x` ends at `x`.
            above = log((sf(x) - top) / (bottom - top))
            below = log((bottom - sf(x)) / (bottom - top))
            @test logccdf(d, x - 1) ≈ above rtol = 1.0e-10
            @test logcdf(d, x - 1) ≈ below atol = 1.0e-10
        end
    end
end
