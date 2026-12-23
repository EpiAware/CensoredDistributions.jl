@testitem "Test struct type" begin
    using Distributions
    @test_throws ArgumentError primary_censored(Normal(1, 2), 7)
    @test_throws ArgumentError primary_censored(7, Uniform(0, 1))
    @test_throws ArgumentError primary_censored([1.0, 2.0], Uniform(0, 1))
    @test_throws ArgumentError interval_censored(7, 1)
    @test_throws ArgumentError interval_censored([1.0, 2.0], 1)
end

@testitem "Default constructor (analytical solver)" begin
    using ConvolvedDistributions: AnalyticalSolver, GaussLegendre
    using Distributions

    dist = Gamma(2.0, 3.0)
    primary = Uniform(0.0, 1.0)
    d = primary_censored(dist, primary)

    @test d.dist === dist
    @test d.primary_event === primary
    @test CensoredDistributions.solver_method(d) isa AnalyticalSolver
    # The default numeric fallback is ConvolvedDistributions' lightweight
    # `GaussLegendre` solver (no Integrals.jl dependency).
    @test CensoredDistributions.solver_method(d).solver isa GaussLegendre
end

@testitem "Constructor with NumericSolver method" begin
    using ConvolvedDistributions: NumericSolver, GaussLegendre
    using Distributions

    dist = LogNormal(1.5, 0.75)
    primary = Uniform(0.0, 1.0)
    d = primary_censored(dist, primary; method = NumericSolver())

    @test d.dist === dist
    @test d.primary_event === primary
    @test CensoredDistributions.solver_method(d) isa NumericSolver
    @test CensoredDistributions.solver_method(d).solver isa GaussLegendre
end

@testitem "Default payload is replaced, an explicit payload is kept" begin
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver,
        GaussLegendre, is_default_payload
    using Distributions

    dist = Gamma(2.0, 3.0)
    primary = Uniform(0.0, 1.0)
    for S in (AnalyticalSolver, NumericSolver)
        # The argument-free solver carries ConvolvedDistributions' default
        # payload, which becomes this package's 8-node rule.
        d_default = primary_censored(dist, primary; method = S())
        m_default = CensoredDistributions.solver_method(d_default)
        @test m_default isa S
        @test m_default.solver isa GaussLegendre{8}

        # An explicit 64-node rule has the default's type but is kept.
        explicit = GaussLegendre(; n = 64)
        @test !is_default_payload(explicit)
        d_explicit = primary_censored(dist, primary; method = S(explicit))
        m_explicit = CensoredDistributions.solver_method(d_explicit)
        @test m_explicit isa S
        @test m_explicit.solver isa GaussLegendre{64}

        # Any other explicit node count is kept too.
        d_32 = primary_censored(
            dist, primary; method = S(GaussLegendre(; n = 32))
        )
        @test CensoredDistributions.solver_method(d_32).solver isa
            GaussLegendre{32}
    end
end

@testitem "Constructor with custom Integrals.jl solver" begin
    using ConvolvedDistributions: AnalyticalSolver
    using Distributions
    using Integrals

    # The optional Integrals.jl extension lets any Integrals.jl algorithm
    # be passed as the solver; it is routed through `IntegralProblem`/`solve`.
    dist = Weibull(2.0, 1.5)
    primary = Uniform(0.0, 1.0)
    custom_solver = HCubatureJL()
    d = primary_censored(
        dist, primary; method = AnalyticalSolver(custom_solver)
    )

    @test CensoredDistributions.solver_method(d) isa AnalyticalSolver
    @test CensoredDistributions.solver_method(d).solver === custom_solver
end

@testitem "Test random generation" begin
    using Distributions
    use_dist = primary_censored(LogNormal(3.5, 1.5), Uniform(1, 2))
    @test length(rand(use_dist, 10)) == 10

    use_dist_trunc = truncated(use_dist, 3, 10)
    use_dist_trunc_rn = rand(use_dist_trunc, 1000000)
    @test length(use_dist_trunc_rn) ≈ 1.0e6
    @test maximum(use_dist_trunc_rn) <= 10
    @test minimum(use_dist_trunc_rn) >= 3
end

@testitem "A mixture delay is the mixture of its censored components" begin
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

@testitem "Params calls" begin
    using Distributions
    use_dist = primary_censored(LogNormal(3.5, 1.5), Uniform(1, 2))
    extracted_params = params(use_dist)
    @test length(extracted_params) == 4
    @test extracted_params[1] ≈ 3.5
    @test extracted_params[3] ≈ 1.0
end

@testitem "CDF constructor and end point" begin
    using Distributions

    use_dist = primary_censored(LogNormal(3.5, 1.5), Uniform(1, 2))
    @test cdf(use_dist, 1.0e8) ≈ 1.0
    @test logcdf(use_dist, -Inf) ≈ -Inf
end

@testitem "CDF against known Exponential analytical solution" begin
    using Distributions

    dist = Exponential(1.0)
    use_dist = primary_censored(dist, Uniform(0, 1))
    # Analytical solution for the pmf of observation in [0,1], [1,2], ...
    expected_pmf_uncond = [
        exp(-1)
        [(1 - exp(-1)) * (exp(1) - 1) * exp(-s) for s in 1:9]
    ]
    # Analytical solution for the cdf
    expected_cdf = [0.0; cumsum(expected_pmf_uncond)]
    # Calculated cdf
    calc_cdf = map(0:10) do t
        cdf(use_dist, t)
    end
    @test expected_cdf ≈ calc_cdf
end

@testitem "Test ccdf" begin
    using Distributions
    use_dist = primary_censored(LogNormal(3.5, 1.5), Uniform(1, 2))
    # The exact upper tail at 1e8 is about 1.3e-23 (z ≈ 9.95), which the
    # ConvolvedDistributions ccdf resolves rather than rounding to zero.
    @test 0.0 <= ccdf(use_dist, 1.0e8) < 1.0e-20
    @test ccdf(use_dist, 0.0) ≈ 1
    @test logccdf(use_dist, 0.0) ≈ 0.0
end

@testitem "primary_censored takes the primary event positionally only" begin
    using Distributions

    dist = LogNormal(1.5, 0.75)
    primary = Uniform(0, 2)
    d = primary_censored(dist, primary)
    @test d isa CensoredDistributions.PrimaryCensored
    @test d.dist === dist
    @test d.primary_event === primary
    # One way to give the primary event: there is no keyword form or default.
    @test_throws MethodError primary_censored(dist)
    @test_throws MethodError primary_censored(dist; primary_event = primary)
end

@testitem "Test logpdf extreme value handling and -Inf edge cases" begin
    using Distributions

    # Test with various distribution types for coverage
    test_distributions = [
        (LogNormal(1.5, 0.75), Uniform(0, 1)),
        (Gamma(2.0, 3.0), Uniform(0.5, 1.5)),
        (Exponential(2.0), Uniform(0, 2)),
        (Weibull(1.5, 2.0), Uniform(0, 0.5)),
    ]

    for (dist, primary) in test_distributions
        @testset "$(typeof(dist)) + $(typeof(primary))" begin
            d = primary_censored(dist, primary)

            @testset "Out-of-support handling" begin
                # Test out-of-support values return -Inf
                # Negative value (outside support)
                @test logpdf(d, -1.0) == -Inf
                @test logpdf(d, -100.0) == -Inf  # Large negative value
            end

            @testset "Extreme value handling" begin
                # Test extreme input values
                @test !isnan(logpdf(d, 0.0))  # Should handle zero
                @test !isnan(logpdf(d, 1.0e-10))  # Very small positive value
                @test !isnan(logpdf(d, 1.0e10))  # Very large value
            end

            @testset "In-support values" begin
                # Test that logpdf is finite for values in support
                test_values = [0.1, 0.5, 1.0, 2.0, 5.0]
                for x in test_values
                    if insupport(d, x)
                        logpdf_val = logpdf(d, x)
                        @test !isnan(logpdf_val)
                        # Either finite or -Inf
                        @test logpdf_val > -Inf || logpdf_val == -Inf
                    end
                end
            end

            @testset "Boundary conditions" begin
                # Test edge cases near distribution boundaries
                min_val = minimum(d)
                max_val = maximum(d)

                if isfinite(min_val)
                    # Just outside minimum
                    @test logpdf(d, min_val - 1.0e-10) == -Inf
                    logpdf_min = logpdf(d, min_val)
                    # At minimum should be well-defined
                    @test !isnan(logpdf_min)
                end

                if isfinite(max_val)
                    # Just outside maximum
                    @test logpdf(d, max_val + 1.0e-10) == -Inf
                    logpdf_max = logpdf(d, max_val)
                    # At maximum should be well-defined
                    @test !isnan(logpdf_max)
                end
            end
        end
    end
end

@testitem "Test logpdf numerical differentiation failure handling" begin
    using Distributions

    # Create a distribution that might cause numerical issues
    dist = LogNormal(10.0, 5.0)  # High variance distribution
    primary = Uniform(0, 1)
    d = primary_censored(dist, primary)

    # Test extreme values that might cause numerical differentiation to fail
    extreme_values = [1.0e-15, 1.0e15, -1.0e10]

    for x in extreme_values
        logpdf_val = logpdf(d, x)
        @test !isnan(logpdf_val)  # Should not return NaN
        if !insupport(d, x)
            @test logpdf_val == -Inf  # Out of support should return -Inf
        end
    end

    # Test that the try-catch block properly handles domain errors
    # by testing values that might cause logsubexp to fail
    tiny_val = nextfloat(minimum(d))  # Just above minimum
    if isfinite(tiny_val)
        logpdf_val = logpdf(d, tiny_val)
        @test !isnan(logpdf_val)  # Should handle edge case gracefully
    end
end

@testitem "Test logpdf consistency with pdf" begin
    using Distributions

    # Test log-pdf consistency: logpdf(d, x) ≈ log(pdf(d, x)) when pdf > 0
    dist = Exponential(1.0)
    primary = Uniform(0, 1)
    d = primary_censored(dist, primary)

    test_values = [0.1, 0.5, 1.0, 2.0, 5.0]

    for x in test_values
        if insupport(d, x)
            pdf_val = pdf(d, x)
            logpdf_val = logpdf(d, x)

            if pdf_val > 0
                @test logpdf_val ≈ log(pdf_val) rtol = 1.0e-10
            else
                @test logpdf_val == -Inf
            end

            # Also test consistency: pdf(d, x) ≈ exp(logpdf(d, x))
            if isfinite(logpdf_val)
                @test pdf_val ≈ exp(logpdf_val) rtol = 1.0e-10
            else
                @test pdf_val ≈ 0.0 atol = 1.0e-15
            end
        end
    end
end

@testitem "Test logpdf with truncated primary censored distributions" begin
    using Distributions

    # Test edge cases with truncated distributions
    dist = Gamma(2.0, 1.0)
    primary = Uniform(0, 1)
    d = primary_censored(dist, primary)
    d_trunc = truncated(d, 1.0, 10.0)

    # Test values outside truncated support return -Inf
    @test logpdf(d_trunc, 0.5) == -Inf  # Below truncation
    @test logpdf(d_trunc, 15.0) == -Inf  # Above truncation

    # Test values within truncated support
    test_values = [1.5, 3.0, 5.0, 8.0]
    for x in test_values
        logpdf_val = logpdf(d_trunc, x)
        @test !isnan(logpdf_val)
        @test isfinite(logpdf_val) || logpdf_val == -Inf
    end

    # Test boundary values
    @test !isnan(logpdf(d_trunc, 1.0))  # At lower bound
    @test !isnan(logpdf(d_trunc, 10.0))  # At upper bound
end

@testitem "ExponentiallyTilted basic integration test" begin
    using ConvolvedDistributions: AnalyticalSolver
    using Distributions

    # Test that ExponentiallyTilted works as a primary event distribution
    delay_dist = LogNormal(1.5, 0.75)
    primary_event = ExponentiallyTilted(0.0, 2.0, 1.0)

    d = primary_censored(delay_dist, primary_event)

    @test typeof(d) <: CensoredDistributions.PrimaryCensored
    @test d.dist === delay_dist
    @test d.primary_event === primary_event
    @test CensoredDistributions.solver_method(d) isa AnalyticalSolver

    # Test basic functionality
    @test isfinite(pdf(d, 1.0))
    @test isfinite(cdf(d, 1.0))
    @test isfinite(logpdf(d, 1.0))
    @test 0.0 ≤ cdf(d, 1.0) ≤ 1.0

    # Test random sampling works
    samples = rand(d, 100)
    @test length(samples) == 100
    @test all(s ≥ 0 for s in samples)
end

@testitem "ExponentiallyTilted growth/decay scenarios" begin
    using Distributions

    delay_dist = Gamma(2.0, 1.0)

    # Test positive r (growth scenario - tilted towards later times)
    growth_primary = ExponentiallyTilted(0.0, 2.0, 1.5)
    d_growth = primary_censored(delay_dist, growth_primary)

    @test typeof(d_growth) <: CensoredDistributions.PrimaryCensored
    @test isfinite(pdf(d_growth, 1.0))
    @test isfinite(cdf(d_growth, 1.0))
    @test 0.0 ≤ cdf(d_growth, 1.0) ≤ 1.0

    # Test negative r (decay scenario - tilted towards earlier times)
    decay_primary = ExponentiallyTilted(0.0, 2.0, -1.2)
    d_decay = primary_censored(delay_dist, decay_primary)

    @test typeof(d_decay) <: CensoredDistributions.PrimaryCensored
    @test isfinite(pdf(d_decay, 1.0))
    @test isfinite(cdf(d_decay, 1.0))
    @test 0.0 ≤ cdf(d_decay, 1.0) ≤ 1.0

    # Test that growth and decay produce different results
    test_x = 1.5
    @test pdf(d_growth, test_x) ≠ pdf(d_decay, test_x)
    @test cdf(d_growth, test_x) ≠ cdf(d_decay, test_x)
end

@testitem "ExponentiallyTilted with multiple delay distributions" begin
    using Distributions

    primary_event = ExponentiallyTilted(0.0, 1.5, 0.8)

    # Test with different delay distributions
    delay_distributions = [
        Gamma(2.0, 1.0),
        LogNormal(1.0, 0.5),
        Exponential(1.5),
    ]

    for delay_dist in delay_distributions
        d = primary_censored(delay_dist, primary_event)

        @test typeof(d) <: CensoredDistributions.PrimaryCensored
        @test d.dist === delay_dist
        @test d.primary_event === primary_event

        # Test basic properties work with each delay distribution
        @test isfinite(pdf(d, 1.0))
        @test isfinite(cdf(d, 1.0))
        @test isfinite(logpdf(d, 1.0))
        @test 0.0 ≤ cdf(d, 1.0) ≤ 1.0

        # Test consistency between pdf and logpdf
        pdf_val = pdf(d, 1.0)
        logpdf_val = logpdf(d, 1.0)
        if pdf_val > 0
            @test abs(log(pdf_val) - logpdf_val) < 1.0e-10
        else
            @test logpdf_val == -Inf
        end

        # Test random sampling
        samples = rand(d, 50)
        @test length(samples) == 50
        @test all(s ≥ 0 for s in samples)
    end
end

@testitem "Test quantile function" begin
    using Distributions

    d = primary_censored(Exponential(1.0), Uniform(0, 1))

    # Test basic functionality: monotonicity and CDF consistency
    test_probs = [0.1, 0.25, 0.5, 0.75, 0.9]
    quantiles = [quantile(d, p) for p in test_probs]

    @test all(diff(quantiles) .≥ 0)  # Monotonic
    @test all(isfinite.(quantiles))  # Finite values
    @test all(quantiles .≥ 0)       # Non-negative (for this distribution)

    # Test CDF roundtrip accuracy
    for (p, q) in zip(test_probs, quantiles)
        @test cdf(d, q) ≈ p rtol = 1.0e-3  # Relaxed for numerical optimization
    end

    # Test boundary cases
    @test quantile(d, 0.0) == minimum(d)
    @test quantile(d, 1.0) == maximum(d)
    @test_throws ArgumentError quantile(d, -0.1)
    @test_throws ArgumentError quantile(d, 1.1)
end

@testitem "Test quantile with truncation" begin
    using Distributions

    truncated_dist = truncated(
        primary_censored(Gamma(2.0, 1.0), Uniform(0, 1)), 1.0, 10.0
    )

    # Test boundary cases
    @test quantile(truncated_dist, 0.0) ≈ 1.0 atol = 1.0e-3
    @test quantile(truncated_dist, 1.0) ≈ 10.0 atol = 1.0e-1

    # Test quantile within bounds
    q50 = quantile(truncated_dist, 0.5)
    @test 1.0 ≤ q50 ≤ 10.0
    @test cdf(truncated_dist, q50) ≈ 0.5 rtol = 1.0e-4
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

@testitem "PrimaryCensored moments match sum and quadrature" begin
    using ConvolvedDistributions: NumericSolver, GaussLegendre
    using Distributions
    using Integrals
    using Random
    using Statistics

    dists = [
        primary_censored(Gamma(2.0, 1.5), Uniform(0.0, 1.0)),
        primary_censored(LogNormal(1.0, 0.5), Uniform(2.0, 5.0)),
        primary_censored(Weibull(2.0, 1.5), Uniform(-2.0, 0.0)),
        primary_censored(Uniform(0.0, 1.0), Uniform(2.0, 5.0)),
    ]
    for d in dists
        @test mean(d) ≈ mean(d.dist) + mean(d.primary_event)
        @test var(d) ≈ var(d.dist) + var(d.primary_event)
        @test std(d) ≈ sqrt(var(d))
    end

    # Check exact analytical sum moments against piecewise CDF quadrature for
    # finite support
    d_fin = primary_censored(
        Uniform(0.0, 1.0), Uniform(2.0, 5.0); method = NumericSolver(QuadGKJL())
    )
    gl = GaussLegendre(; n = 64)
    lo = minimum(d_fin)
    knots = (2.0, 3.0, 5.0, 6.0)
    q_ex = lo + sum(
        CensoredDistributions.ConvolvedDistributions.integrate(
            gl, x -> 1.0 - cdf(d_fin, x), knots[i], knots[i + 1]
        )
            for i in 1:3
    )
    q_ex2 = lo^2 + sum(
        CensoredDistributions.ConvolvedDistributions.integrate(
            gl, x -> 2.0 * x * (1.0 - cdf(d_fin, x)), knots[i], knots[i + 1]
        )
            for i in 1:3
    )
    @test mean(d_fin) ≈ q_ex atol = 1.0e-6
    @test var(d_fin) ≈ q_ex2 - q_ex^2 atol = 1.0e-6

    # Check empirical mean/var parity for unbounded shifted Gamma
    rng = MersenneTwister(42)
    samples = rand(rng, dists[3], 50_000)
    @test mean(dists[3]) ≈ mean(samples) atol = 0.05
    @test var(dists[3]) ≈ var(samples) atol = 0.1

    # Boundary returns must match interior return type (no Union{Float64, Dual}
    # or Inf->NaN)
    d_f32 = primary_censored(Gamma(2.0f0, 1.5f0), Uniform(1.0f0, 2.0f0))
    d_num_f32 = primary_censored(
        Gamma(2.0f0, 1.5f0), Uniform(1.0f0, 2.0f0); method = NumericSolver()
    )
    for dist_i in (d_f32, d_num_f32)
        T_cdf = typeof(cdf(dist_i, 2.5f0))
        T_logcdf = typeof(logcdf(dist_i, 2.5f0))
        @test @inferred(cdf(dist_i, 0.5f0)) === zero(T_cdf)
        @test @inferred(logcdf(dist_i, 0.5f0)) === convert(T_logcdf, -Inf)
        @test @inferred(cdf(dist_i, Inf32)) === one(T_cdf)
        @test @inferred(logcdf(dist_i, Inf32)) === zero(T_logcdf)
    end
end

@testitem "method carries the quadrature payload" begin
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver
    using Distributions
    using Integrals

    dist = Gamma(2.0, 1.5)
    primary = truncated(Normal(0.5, 0.3), 0.0, 1.0)
    d = primary_censored(dist, primary; method = AnalyticalSolver(QuadGKJL()))
    @test CensoredDistributions.solver_method(d) isa AnalyticalSolver
    @test CensoredDistributions.solver_method(d).solver isa QuadGKJL
    ref = primary_censored(dist, primary; method = NumericSolver())
    @test cdf(d, 2.0) ≈ cdf(ref, 2.0) atol = 1.0e-8

    dic = double_interval_censored(
        dist, Uniform(0, 1); interval = 1.0, method = AnalyticalSolver(
            QuadGKJL()
        )
    )
    @test pdf(dic, 2.0) > 0

    @test_throws ArgumentError primary_censored(
        dist, primary; method = :numeric
    )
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
    using ConvolvedDistributions: AnalyticalSolver, NumericSolver
    using Distributions
    using QuadGK: quadgk

    # The default payload (eight nodes per panel) against an adaptive
    # reference P(X + P <= x) = ∫ F_X(x - u) f_P(u) du, including a heavy
    # tail and a primary event with unbounded support.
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
                @test cdf(d, x) ≈ average(cdf) atol = 1.0e-7
                @test ccdf(d, x) ≈ average(ccdf) atol = 1.0e-7
                @test pdf(d, x) ≈ average(pdf) atol = 1.0e-6
                @test cdf(d, quantile(d, cdf(d, x))) ≈ cdf(d, x) atol = 1.0e-4
            end
        end
    end
    # The default payload is this package's eight-node rule; a 64-node rule
    # passed through `solver` is kept.
    d = primary_censored(Gamma(2.0, 1.0), Uniform(0.0, 1.0))
    @test CensoredDistributions.solver_method(d).solver.n == 8
    @test CensoredDistributions.solver_method(
        primary_censored(
            Gamma(2.0, 1.0), Uniform(0.0, 1.0); method = NumericSolver()
        )
    ).solver.n == 8
end
