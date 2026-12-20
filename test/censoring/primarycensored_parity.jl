@testsnippet PrimaryCensoredParity begin
    using CensoredDistributions, Distributions
    using LegacyPrimaryCensored: LegacyPrimaryCensored as Legacy

    # Delay families x primary windows from #928. The legacy package had
    # closed forms only for Gamma, LogNormal and Weibull with a `Uniform`
    # primary, so the other pairs compare a ConvolvedDistributions closed form
    # with the legacy quadrature.
    const PARITY_DELAYS = (
        Gamma(2.0, 1.5), LogNormal(1.5, 0.75), Weibull(1.7, 2.0),
        Exponential(1.5), Normal(4.0, 1.0),
    )
    const PARITY_WINDOWS = (Uniform(0.0, 1.0), Uniform(0.5, 3.5))

    function parity_grid(pe)
        a = minimum(pe)
        w = maximum(pe) - a
        interior = collect(range(0.01, 50.0; length = 40))
        edges = [a, a + w / 2, a + w, a + 2w]
        return vcat(interior, edges, [-1.0, 1.0e10])
    end

    pair(delay, pe) = (
        primary_censored(delay, pe), Legacy.primary_censored(delay, pe),
    )
end

@testitem "PrimaryCensored matches the legacy cdf and logcdf" setup = [
    PrimaryCensoredParity,
] begin
    for delay in PARITY_DELAYS, pe in PARITY_WINDOWS
        new, old = pair(delay, pe)
        for x in parity_grid(pe)
            @test cdf(new, x) ≈ cdf(old, x) atol = 1.0e-8
            @test ccdf(new, x) ≈ ccdf(old, x) atol = 1.0e-8
            # Near log(1) = 0 the two agree to the cdf tolerance, not rtol.
            if cdf(old, x) > 1.0e-10
                ref = logcdf(old, x)
                @test logcdf(new, x) ≈ ref rtol = 1.0e-6 atol = 1.0e-8
            end
        end
    end
end

@testitem "PrimaryCensored matches the legacy numeric path" setup = [
    PrimaryCensoredParity,
] begin
    using ConvolvedDistributions: NumericSolver
    for delay in PARITY_DELAYS, pe in PARITY_WINDOWS
        new = primary_censored(delay, pe; method = NumericSolver())
        old = Legacy.primary_censored(
            delay, pe; method = Legacy.NumericSolver()
        )
        for x in parity_grid(pe)
            @test cdf(new, x) ≈ cdf(old, x) atol = 1.0e-8
        end
    end
end

@testitem "PrimaryCensored pdf matches the legacy finite difference" setup = [
    PrimaryCensoredParity,
] begin
    # The legacy density was a central difference of logcdf with step 1e-8,
    # so it agrees with the exact density only to that order.
    for delay in PARITY_DELAYS, pe in PARITY_WINDOWS
        new, old = pair(delay, pe)
        for x in parity_grid(pe)
            insupport(old, x) || continue
            @test pdf(new, x) ≈ pdf(old, x) atol = 1.0e-6
        end
    end
end

@testitem "PrimaryCensored quantile matches the legacy quantile" setup = [
    PrimaryCensoredParity,
] begin
    for delay in PARITY_DELAYS, pe in PARITY_WINDOWS
        new, old = pair(delay, pe)
        # Both invert the cdf numerically to a loose tolerance; the shared
        # quantile_by_optimisation (#919) must be at least as accurate as
        # the legacy solve, and within 1e-4 in cdf.
        for p in (0.1, 0.25, 0.5, 0.75, 0.9)
            q = quantile(new, p)
            q_old = quantile(old, p)
            err = abs(cdf(new, q) - p)
            @test err <= max(abs(cdf(old, q_old) - p), 1.0e-4)
            @test q ≈ q_old rtol = 1.0e-2
        end
    end
end

@testitem "PrimaryCensored matches the legacy non-Uniform primary" setup = [
    PrimaryCensoredParity,
] begin
    pe = ExponentiallyTilted(0.0, 1.0, 0.5)
    for delay in (Gamma(2.0, 1.5), LogNormal(1.5, 0.75))
        new, old = pair(delay, pe)
        for x in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
            @test cdf(new, x) ≈ cdf(old, x) atol = 1.0e-6
        end
    end
end

@testitem "double_interval_censored matches the legacy pipeline" setup = [
    PrimaryCensoredParity,
] begin
    for delay in PARITY_DELAYS
        new = double_interval_censored(
            delay, Uniform(0, 1); upper = 15.0, interval = 1.0
        )
        old_pc = Legacy.primary_censored(delay, Uniform(0.0, 1.0))
        old = interval_censored(truncated(old_pc; upper = 15.0), 1.0)
        for x in 0.0:1.0:14.0
            @test pdf(new, x) ≈ pdf(old, x) atol = 1.0e-8
            # In the far tail the legacy pdf loses digits to cancellation in
            # its cdf differences, so log-scale agreement is only checked
            # where the mass is not negligible.
            if pdf(old, x) > 1.0e-10
                @test logpdf(new, x) ≈ logpdf(old, x) rtol = 1.0e-6
            end
        end
    end
end

@testitem "PrimaryCensored legacy support, moments and truncation" setup = [
    PrimaryCensoredParity,
] begin
    for delay in PARITY_DELAYS, pe in PARITY_WINDOWS
        new, old = pair(delay, pe)
        @test minimum(new) == minimum(old)
        @test maximum(new) == maximum(old)
        @test mean(new) ≈ mean(old)
        @test var(new) ≈ var(old)
        @test params(new) == params(old)
        tnew = truncated(new; upper = 15.0)
        told = truncated(old; upper = 15.0)
        for x in (0.5, 2.0, 5.0, 10.0)
            @test cdf(tnew, x) ≈ cdf(told, x) atol = 1.0e-8
        end
    end
end
