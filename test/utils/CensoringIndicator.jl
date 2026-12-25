@testitem "indicate_censoring scores exact and censored observations" setup = [
    CensoringSetup,
] begin
    # Each law, the law behind it, and a value to score.
    base = Gamma(2.0, 1.5)
    cases = (
        (interval_censored(base, 1.0), 2.5),
        (primary_censored(DELAY, DAY), 3.0),
        (censored(base; upper = 4.0), 4.0),
        (truncated(base; lower = 0.5), 1.0),
    )
    for (law, x) in cases
        d = indicate_censoring(law)
        @test d.dist === law
        for f in (pdf, logpdf, cdf, logcdf, ccdf, logccdf)
            censored = @inferred f(d, (value = x, censored = true))
            @test censored == f(law, x)
            exact = f(d, (value = x, censored = false))
            @test exact == f(get_dist(law), x)
            # Without an indicator the observation is a censored one.
            @test f(d, x) == censored
        end

        # A table of records, and a table of one.
        values = [x, x + 1, x]
        flags = [true, false, false]
        by_hand = logpdf(law, x) + logpdf(get_dist(law), x + 1) +
            logpdf(get_dist(law), x)
        @test loglikelihood(d, (; values, censored = flags)) ≈ by_hand
        single = (value = x, censored = false)
        @test loglikelihood(d, single) == logpdf(d, single)
    end
end

@testitem "indicate_censoring is otherwise the law it holds" setup = [
    CensoringSetup,
] begin
    law = interval_censored(DELAY, 1.0)
    d = indicate_censoring(law)
    for f in (minimum, maximum, params, eltype)
        @test f(d) == f(law)
    end
    @test insupport(d, 2.0)
    @test !insupport(d, -1.0)
    @test quantile(d, 0.4) == quantile(law, 0.4)
    @test rand(Xoshiro(1), d, 100) == rand(Xoshiro(1), law, 100)
end

@testitem "CensoringIndicator right-censors a count truncated from below" begin
    using Distributions

    # One case is censored at the truncation's own lower bound, where every
    # count is at or above the limit.
    for law in (Poisson(3.0), NegativeBinomial(2, 0.4)), top in (Inf, 10)
        lawt = truncated(law, 1, top)
        mass = sum(k -> pdf(law, k), 1:min(top, 200))
        for limit in 1:4
            d = indicate_censoring(censored(lawt; upper = limit))
            obs = (value = limit, censored = true)
            exact = sum(k -> pdf(law, k), limit:min(top, 200)) / mass
            @test pdf(d, obs) ≈ exact
            @test logpdf(d, obs) ≈ log(exact) atol = 1.0e-12
            @test logpdf(d, limit) == logpdf(d, obs)
        end
        d = indicate_censoring(censored(lawt; upper = 3))
        @test logpdf(d, (value = 2, censored = true)) ≈ logpdf(lawt, 2)
        @test logpdf(d, (value = 3, censored = false)) == logpdf(lawt, 3)
        both = indicate_censoring(censored(lawt; lower = 2, upper = 2))
        @test logpdf(both, (value = 2, censored = true)) == 0
    end
end
