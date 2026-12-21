@testitem "latent wraps [primary, observed] as a multivariate law" begin
    using ConvolvedDistributions: get_dist
    using CensoredDistributions: latent
    using Distributions

    d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
    ld = latent(d)

    @test ld isa CensoredDistributions.Latent
    @test ld isa Distribution{Multivariate, Continuous}
    @test length(ld) == 2
    # The plain distribution stays the univariate marginal default.
    @test d isa UnivariateDistribution

    # Accessors delegate to the wrapped distribution.
    @test get_dist(ld) === get_dist(d)
    @test CensoredDistributions.get_primary_event(ld) ===
        CensoredDistributions.get_primary_event(d)
end

@testitem "latent rand produces the labelled record (primary, observed)" begin
    using CensoredDistributions: latent
    using Distributions, Random

    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)
    ld = latent(primary_censored(delay, pe))

    rng = MersenneTwister(42)
    x = rand(rng, ld)
    # The draw is a labelled NamedTuple (scored as `[primary, observed]`).
    @test x isa NamedTuple
    @test keys(x) == (:primary, :observed)
    @test insupport(pe, x.primary)   # primary drawn from the primary prior
    @test x.observed >= x.primary    # observed = primary + non-negative delay

    # The labelled record round-trips through logpdf, matched by field name.
    @test logpdf(ld, x) ≈ logpdf(ld, [x.primary, x.observed])
    # Field order does not matter; the names do.
    @test logpdf(ld, (observed = x.observed, primary = x.primary)) ≈
        logpdf(ld, x)
end

@testitem "latent rand(d, n) batches n labelled records (no overflow)" begin
    using CensoredDistributions: latent
    using Distributions, Random

    # `rand(d, n)` must batch into n independent labelled records without
    # recursing through the Distributions multivariate matrix fallback.
    pe = Uniform(0, 1)
    ld = latent(primary_censored(LogNormal(1.4, 0.5), pe))

    rng = MersenneTwister(1)
    draws = rand(rng, ld, 5)
    @test draws isa AbstractVector
    @test length(draws) == 5
    # Each is a valid latent record with the right schema.
    @test all(x -> x isa NamedTuple, draws)
    @test all(x -> keys(x) == (:primary, :observed), draws)
    @test all(x -> insupport(pe, x.primary), draws)
    @test all(x -> x.observed >= x.primary, draws)

    # The no-rng count form batches too, and a seeded rng is reproducible.
    @test length(rand(ld, 4)) == 4
    @test rand(MersenneTwister(7), ld, 3) == rand(MersenneTwister(7), ld, 3)

    # A non-`Int` `Integer` count (e.g. `Int32`) dispatches to the generic
    # `::Integer` batch methods rather than the `::Int` disambiguator.
    @test length(rand(rng, ld, Int32(3))) == 3
    @test length(rand(ld, Int32(2))) == 2
end

@testitem "marginal is the inverse of latent (idempotent)" begin
    using CensoredDistributions: latent, marginal
    using Distributions

    d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
    ld = latent(d)
    # marginal unwraps a Latent back to the marginal distribution it carries.
    @test marginal(ld) === d
    @test marginal(latent(d)) == d
    # Idempotent: a non-Latent distribution is returned unchanged.
    @test marginal(d) === d
    @test marginal(marginal(ld)) === marginal(ld)
end

@testitem "latent joint logpdf = primary prior + conditional" begin
    using CensoredDistributions: latent
    using Distributions
    using CensoredDistributions: PrimaryConditional

    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)
    d = primary_censored(delay, pe)
    ld = latent(d)

    for (p, y) in [(0.3, 2.7), (0.1, 1.0), (0.9, 5.4)]
        expected = logpdf(pe, p) + logpdf(PrimaryConditional(d, p), y)
        @test logpdf(ld, [p, y]) ≈ expected
    end
end

@testitem "latent scalar density: conditional on a passed primary" begin
    using CensoredDistributions: latent, marginal
    using Distributions
    using CensoredDistributions: PrimaryConditional, marginal

    # `latent(d)` scalar density is the latent conditional form; with a primary
    # passed it is the deterministic `PrimaryConditional(d, p)` kernel.
    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)
    d = primary_censored(delay, pe)
    ld = latent(d)

    for (p, y) in [(0.3, 2.7), (0.1, 1.0), (0.9, 5.4)]
        cond = PrimaryConditional(d, p)
        # Deterministic: equals the conditional kernel, repeatable.
        @test logpdf(PrimaryConditional(ld, p), y) == logpdf(cond, y)
        @test logpdf(PrimaryConditional(ld, p), y) == logpdf(
            PrimaryConditional(ld, p), y
        )
        @test pdf(PrimaryConditional(ld, p), y) == pdf(cond, y)
        @test cdf(PrimaryConditional(ld, p), y) == cdf(cond, y)
        @test logcdf(PrimaryConditional(ld, p), y) == logcdf(cond, y)
        @test ccdf(PrimaryConditional(ld, p), y) == ccdf(cond, y)
        @test logccdf(PrimaryConditional(ld, p), y) == logccdf(cond, y)
        # The bare conditional is the delay shifted by `p`, no quadrature.
        @test logpdf(PrimaryConditional(ld, p), y) ≈ logpdf(delay, y - p)
    end

    # The conditional is not the marginal pointwise.
    @test logpdf(PrimaryConditional(ld, 0.3), 2.7) != logpdf(marginal(ld), 2.7)
end

@testitem "latent conditionals are scored through PrimaryConditional" begin
    using CensoredDistributions: latent
    using Distributions

    # A latent law is the joint [primary, observed] law; its observed density
    # given a primary is `PrimaryConditional`, the one way to score it.
    d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
    ld = latent(d)
    for f in (logpdf, pdf, cdf, logcdf, ccdf, logccdf)
        @test f(PrimaryConditional(ld, 0.3), 2.7) ==
            f(PrimaryConditional(d, 0.3), 2.7)
    end
    @test quantile(PrimaryConditional(ld, 0.3), 0.5) ==
        quantile(PrimaryConditional(d, 0.3), 0.5)

    # Many records sharing one law: one vectorised term, equal to the sum of
    # the scalar conditionals, for the law or its latent wrapper.
    ps = [0.2, 0.5, 0.9]
    ys = [1.5, 3.0, 4.2]
    scalar = sum(logpdf(PrimaryConditional(d, ps[i]), ys[i]) for i in 1:3)
    @test logpdf(PrimaryConditional(d, ps), ys) ≈ scalar
    @test logpdf(PrimaryConditional(ld, ps), ys) ≈ scalar
    @test length(PrimaryConditional(d, ps)) == 3
    @test insupport(PrimaryConditional(d, ps), ys)
    @test length(rand(PrimaryConditional(d, ps))) == 3
    @test_throws DimensionMismatch logpdf(PrimaryConditional(d, ps), ys[1:2])
end

@testitem "latent scalar density: equivalence in expectation only" begin
    using CensoredDistributions: latent, marginal
    using Distributions, Random
    using CensoredDistributions: get_primary_event, marginal

    # The mean over sampled primaries of the conditional density equals the
    # marginal density, though no single conditional call equals it pointwise.
    delay = LogNormal(1.0, 0.5)
    pe = Uniform(0, 1)
    d = primary_censored(delay, pe)
    ld = latent(d)

    rng = MersenneTwister(20260630)
    for y in (1.5, 3.0, 5.0)
        # Monte-Carlo mean of the conditional density over sampled primaries.
        est = mean(
            pdf(PrimaryConditional(ld, rand(rng, pe)), y) for _ in 1:200_000
        )
        @test isapprox(est, pdf(marginal(ld), y); rtol = 2.0e-2)
        # No single conditional draw equals the marginal; only the mean does.
        @test pdf(PrimaryConditional(ld, 0.5), y) != pdf(marginal(ld), y)
    end
end

@testitem "latent scalar quantile and conditional draw" begin
    using CensoredDistributions: latent
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional

    delay = LogNormal(1.2, 0.4)
    pe = Uniform(0, 1)
    d = primary_censored(delay, pe)
    ld = latent(d)

    # Quantile given a passed primary equals the kernel's, the delay quantile
    # shifted by `p`.
    p = 0.4
    @test quantile(PrimaryConditional(ld, p), 0.5) ==
        quantile(PrimaryConditional(d, p), 0.5)
    @test quantile(PrimaryConditional(ld, p), 0.5) ≈ p + quantile(delay, 0.5)

    # A conditional draw given `p` lands above `p`; the observed-only draw is
    # just `rand` on the conditional.
    r = rand(MersenneTwister(1), PrimaryConditional(d, p))
    @test r > p
    # Reproducible under a seeded rng.
    @test rand(MersenneTwister(3), PrimaryConditional(d, p)) ==
        rand(MersenneTwister(3), PrimaryConditional(d, p))
end

@testitem "latent moments: [primary, observed] vector, observed numeric" begin
    using CensoredDistributions: latent, marginal
    using Distributions, Random, Statistics

    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)

    # Every moment is the length-2 vector over the [primary, observed]
    # marginals. The primary entry is closed-form; the observed entry is numeric
    # (median via the marginal quantile, mean/var via a fixed-seed Monte Carlo
    # estimate).
    bare = latent(primary_censored(delay, pe))
    mb, vb, sb, medb = mean(bare), var(bare), std(bare), median(bare)
    for x in (mb, vb, sb, medb)
        @test length(x) == 2
    end
    @test mb[1] ≈ mean(pe)
    @test vb[1] ≈ var(pe)
    @test sb ≈ sqrt.(vb)
    @test medb[1] ≈ median(pe)
    @test medb[2] ≈ median(marginal(bare))

    # Bare observed = primary + delay (independent), so mean/var are exact
    # closed forms.
    @test mb[2] ≈ mean(pe) + mean(delay)
    @test vb[2] ≈ var(pe) + var(delay)

    # Fixed-seed: deterministic across repeated calls.
    @test mean(bare) == mean(bare)
    @test var(bare) == var(bare)

    # Interval-censored + truncated pipeline: the observed entry matches an
    # independent Monte Carlo estimate of the observed marginal.
    pipe = latent(
        double_interval_censored(delay, pe; upper = 10, interval = 1)
    )
    mp, vp = mean(pipe), var(pipe)
    ref = rand(Xoshiro(11), marginal(pipe), 2_000_000)
    @test isapprox(mp[1], mean(pe); rtol = 2.0e-2)
    @test isapprox(mp[2], mean(ref); rtol = 3.0e-2)
    @test isapprox(vp[2], var(ref); rtol = 5.0e-2)
    @test median(pipe)[2] ≈ median(marginal(pipe))
end

@testitem "PrimaryConditional scores the delay at the implied gap" begin
    using CensoredDistributions: latent
    using Distributions
    using CensoredDistributions: PrimaryConditional

    delay = LogNormal(1.5, 0.75)
    d = primary_censored(delay, Uniform(0, 1))

    for (p, y) in [(0.3, 2.7), (0.0, 1.0), (0.5, 4.0)]
        @test logpdf(PrimaryConditional(d, p), y) ≈ logpdf(delay, y - p)
    end

    # Works on the Latent wrapper too (delegates to the wrapped distribution).
    @test logpdf(PrimaryConditional(latent(d), 0.3), 2.7) ≈
        logpdf(delay, 2.7 - 0.3)
end

@testitem "latent rand observed times round-trip to the marginal cdf" begin
    using CensoredDistributions: latent
    using Distributions, Random

    # Keeping the observed component of many latent draws recovers the marginal
    # observed-delay cdf.
    d = primary_censored(LogNormal(1.4, 0.5), Uniform(0, 1))
    ld = latent(d)

    rng = MersenneTwister(20240610)
    obs = [rand(rng, ld).observed for _ in 1:200_000]
    for x in [1.0, 3.0, 6.0]
        empirical = count(<=(x), obs) / length(obs)
        @test isapprox(empirical, cdf(d, x); atol = 5.0e-3)
    end
end

@testitem "latent joint integrates over the primary to the marginal" begin
    using CensoredDistributions: latent
    using Distributions

    # A high-resolution trapezoidal integration of the latent joint over the
    # primary window reproduces the analytic marginal pdf/cdf.
    for (
            delay,
            pe,
        ) in [
            (LogNormal(1.5, 0.75), Uniform(0.0, 1.0)),
            (Gamma(2.0, 1.0), Uniform(0.0, 1.0)),
            (Weibull(2.0, 1.5), Uniform(0.0, 2.0)),
        ]
        dm = primary_censored(delay, pe)
        ld = latent(dm)
        lo, hi = minimum(pe), maximum(pe)

        # ∫ exp(logpdf(ld, [p, y])) dp over the primary window.
        function integrate_pdf(y; n = 200_000)
            ps = range(lo, hi; length = n)
            vals = map(p -> exp(logpdf(ld, [p, y])), ps)
            return sum((vals[1:(end - 1)] .+ vals[2:end]) ./ 2) * step(ps)
        end
        # ∫ pdf(prior, p) * cdf(conditional, x) dp recovers the cdf.
        function integrate_cdf(x; n = 200_000)
            ps = range(lo, hi; length = n)
            vals = map(ps) do p
                exp(logpdf(CensoredDistributions.get_primary_event(ld), p)) *
                    cdf(CensoredDistributions.PrimaryConditional(ld, p), x)
            end
            return sum((vals[1:(end - 1)] .+ vals[2:end]) ./ 2) * step(ps)
        end

        for y in [1.0, 2.5, 4.0]
            @test isapprox(integrate_pdf(y), pdf(dm, y); rtol = 1.0e-3)
        end
        for x in [1.0, 2.5, 4.0]
            @test isapprox(integrate_cdf(x), cdf(dm, x); rtol = 1.0e-3)
        end
    end
end

@testitem "latent conditional equals the marginal in expectation" begin
    using CensoredDistributions: latent
    using Distributions, Random, Statistics
    using CensoredDistributions: PrimaryConditional, get_primary_event

    # The latent form conditions on a sampled primary, so it matches the
    # marginal only in expectation over the primary prior,
    #   E_p[cdf(PrimaryConditional(d, p), x)] = cdf(marginal(d), x),
    # estimated here by Monte Carlo over `rand` draws of the primary.
    rng = MersenneTwister(20260629)
    n = 400_000

    for (
            delay,
            pe,
        ) in [
            (LogNormal(1.5, 0.75), Uniform(0.0, 1.0)),
            (Gamma(2.0, 1.0), Uniform(0.0, 2.0)),
        ]
        dm = primary_censored(delay, pe)
        ld = latent(dm)
        ps = rand(rng, CensoredDistributions.get_primary_event(ld), n)
        for x in [1.0, 2.5, 5.0]
            mc_cdf = mean(cdf(PrimaryConditional(ld, p), x) for p in ps)
            mc_pdf = mean(pdf(PrimaryConditional(ld, p), x) for p in ps)
            @test isapprox(mc_cdf, cdf(dm, x); atol = 5.0e-3)
            @test isapprox(mc_pdf, pdf(dm, x); atol = 5.0e-3)
        end
        # A single draw is genuinely conditional: one realised primary gives a
        # shifted conditional, not the marginal cdf.
        one_p = rand(rng, CensoredDistributions.get_primary_event(ld))
        @test cdf(PrimaryConditional(ld, one_p), 2.5) != cdf(dm, 2.5)
    end
end

@testitem "double_interval_censored in marginal and latent forms" begin
    using CensoredDistributions: latent, marginal
    using Distributions

    # The censoring wrappers work for both forms. The latent form samples the
    # primary and keeps the secondary interval/truncation on the total
    # `p + delay`, so the conditional is not the bare delay and the joint
    # integrates to the analytic double_interval_censored marginal.
    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)

    dm = double_interval_censored(delay, pe; interval = 1)
    ld = latent(dm)

    @test marginal(ld) === dm
    for (p, y) in [(0.3, 2.7), (0.1, 1.0), (0.9, 5.4)]
        # The conditional keeps the secondary interval, so it differs from the
        # bare-delay shift.
        @test logpdf(ld, [p, y]) != logpdf(pe, p) + logpdf(delay, y - p)
        cond = CensoredDistributions.PrimaryConditional(dm, p)
        @test logpdf(ld, [p, y]) ≈ logpdf(pe, p) + logpdf(cond, y)
    end

    # Truncated + interval-censored double form keeps both modifiers.
    dtic = double_interval_censored(delay, pe; upper = 10, interval = 1)
    ltic = latent(dtic)
    @test marginal(ltic) === dtic
    for (p, y) in [(0.2, 3.0), (0.5, 6.0)]
        cond = CensoredDistributions.PrimaryConditional(dtic, p)
        @test logpdf(ltic, [p, y]) ≈ logpdf(pe, p) + logpdf(cond, y)
    end
end

@testitem "latent pipeline joint integrates to the analytic marginal" begin
    using CensoredDistributions: latent
    using Distributions
    using CensoredDistributions: PrimaryConditional, get_primary_event

    # The latent `double_interval_censored` joint, integrated over the primary,
    # reproduces the analytic interval-censored (and truncated) marginal. Covers
    # interval-only, interval+upper, interval+lower+upper.
    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)

    function integrate_joint(marg, y; n = 200_000)
        ld = latent(marg)
        ps = range(0.0, 1.0; length = n)
        vals = map(ps) do p
            pdf(pe, p) * exp(logpdf(PrimaryConditional(ld, p), y))
        end
        return sum((vals[1:(end - 1)] .+ vals[2:end]) ./ 2) * step(ps)
    end

    margs = [
        double_interval_censored(delay, pe; interval = 1),
        double_interval_censored(delay, pe; upper = 10, interval = 1),
        double_interval_censored(
            delay, pe; lower = 0.5, upper = 12, interval = 1
        ),
    ]
    for marg in margs
        for y in [0.0, 1.0, 3.0, 6.0, 9.0]
            @test isapprox(
                integrate_joint(marg, y), pdf(marg, y); atol = 5.0e-4
            )
        end
    end
end

@testitem "latent truncated equivalence guards the marginal Z" begin
    using CensoredDistributions: latent
    using Distributions
    using CensoredDistributions: PrimaryConditional

    # E_p[latent] over the primary reproduces the analytic
    # double_interval_censored marginal to the numerical floor even for a
    # sensitive truncation window: the lower bound sits near the delay mode, so
    # a one-day primary shift swings the per-primary truncation mass materially.
    # This locks in the marginal (primary-integrated) truncation constant; a
    # per-primary Z with the plain prior would bias this by ~1e-3 and up to ~21%
    # for coarse primary windows, far above the floor here.
    function integrate_joint(marg, pe, y; n = 200_000)
        ld = latent(marg)
        lo, hi = minimum(pe), maximum(pe)
        ps = range(lo, hi; length = n)
        vals = map(
            p -> pdf(pe, p) * exp(logpdf(PrimaryConditional(ld, p), y)), ps
        )
        return sum((vals[1:(end - 1)] .+ vals[2:end]) ./ 2) * step(ps)
    end

    delay = LogNormal(1.0, 0.5)
    for (
            pe,
            lower,
            upper,
            ys,
        ) in [
            (Uniform(0, 1), 2.0, 6.0, 0.0:1.0:6.0),
            (Uniform(0, 3), 2.0, 8.0, 0.0:1.0:8.0),
        ]
        marg = double_interval_censored(
            delay, pe; lower = lower, upper = upper, interval = 1
        )
        err = maximum(
            abs(integrate_joint(marg, pe, y) - pdf(marg, y))
                for y in ys
        )
        @test err < 1.0e-9
    end
end

@testitem "latent reaches through interval/truncation wrappers" begin
    using ConvolvedDistributions: get_dist
    using CensoredDistributions: latent, marginal
    using Distributions
    using CensoredDistributions: get_primary_event, get_dist, PrimaryConditional

    # A bare double_interval_censored wraps its PrimaryCensored in an
    # IntervalCensored (and Truncated when bounds are given); latent over it
    # must build, sample and score through the wrappers, keeping the secondary
    # interval.
    delay = LogNormal(1.5, 0.75)
    pe = Uniform(0, 1)

    # Interval-censored distribution.
    dic = double_interval_censored(delay, pe; interval = 1)
    @test dic isa CensoredDistributions.IntervalCensored
    lic = latent(dic)
    @test CensoredDistributions.get_primary_event(lic) === pe
    # The latent conditional keeps the secondary interval, so it differs from
    # the bare-delay shift.
    lpc = latent(primary_censored(delay, pe))
    for (p, y) in [(0.3, 2.7), (0.1, 1.0), (0.9, 5.4)]
        @test logpdf(lic, [p, y]) != logpdf(lpc, [p, y])
        cond = PrimaryConditional(dic, p)
        @test logpdf(lic, [p, y]) ≈ logpdf(pe, p) + logpdf(cond, y)
    end
    # `rand` runs (no MethodError) and is in support.
    r = rand(lic)
    @test r.observed >= 0
    @test marginal(lic) == dic

    # Truncated + interval-censored dist: get_primary_event reaches through
    # both.
    dtic = double_interval_censored(delay, pe; upper = 10, interval = 1)
    ltic = latent(dtic)
    @test CensoredDistributions.get_primary_event(ltic) === pe
    cond = PrimaryConditional(dtic, 0.3)
    @test logpdf(ltic, [0.3, 2.7]) ≈ logpdf(pe, 0.3) + logpdf(cond, 2.7)
end

@testitem "interval-of-latent conditional enforces secondary >= primary" begin
    using CensoredDistributions: latent, marginal
    using Distributions, Random, Statistics
    using CensoredDistributions: get_primary_event, marginal

    # The interval-censored conditional raises its lower bound to the primary
    # (secondary >= primary), so a primary inside a record's interval keeps
    # positive mass and a finite log density; a primary at or after the whole
    # interval is infeasible and stays `-Inf`.
    delay = LogNormal(1.5, 0.75)
    # A wide primary window (0, 3) lets a sampled primary fall inside or past
    # the unit interval containing y = 1 ([1, 2)).
    dic = double_interval_censored(
        delay, Uniform(0, 3); upper = 12, interval = 1
    )
    ld = latent(dic)

    # Primary before the interval and primaries inside [1, 2): all finite, the
    # interior primaries kept in support by the clamp.
    for p in (0.5, 1.0, 1.5, 1.99)
        @test isfinite(logpdf(PrimaryConditional(ld, p), 1.0))
    end
    # Primary at or after the interval upper: genuinely infeasible, `-Inf`.
    @test logpdf(PrimaryConditional(ld, 2.0), 1.0) == -Inf
    @test logpdf(PrimaryConditional(ld, 2.5), 1.0) == -Inf

    # A record flooring to zero sits in `[0, 1)`, with the interval's lower edge
    # at the delay's support boundary; the below-support term is omitted so the
    # log density stays finite (gradient safety covered in the AD suite).
    for p in (0.0, 0.3, 0.7, 0.99)
        @test isfinite(logpdf(PrimaryConditional(ld, p), 0.0))
    end

    # The clamp is density-preserving: the conditional still matches the
    # marginal in expectation.
    pe = CensoredDistributions.get_primary_event(ld)
    rng = MersenneTwister(20260702)
    ps = rand(rng, pe, 400_000)
    for y in (1.0, 3.0, 5.0)
        est = mean(pdf(PrimaryConditional(ld, p), y) for p in ps)
        @test isapprox(est, pdf(marginal(ld), y); atol = 5.0e-3)
    end
end
@testitem "batched latent logpdf sums the per-record conditional" begin
    using CensoredDistributions: latent
    using Distributions

    delay = LogNormal(1.5, 0.75)
    dist = latent(
        double_interval_censored(delay, Uniform(0, 3); upper = 10, interval = 1)
    )
    ys = [0.0, 1.0, 2.0, 3.0, 5.0, 0.0, 4.0]
    ps = [0.2, 0.4, 0.6, 0.8, 0.5, 0.9, 0.3]

    # The batched form equals the sum of the scalar conditional, for both the
    # pipeline and a bare primary-censored distribution.
    @test logpdf(PrimaryConditional(dist, ps), ys) ≈
        sum(
        logpdf(PrimaryConditional(dist, ps[i]), ys[i])
            for i in eachindex(ys)
    )
    bare = latent(primary_censored(delay, Uniform(0, 1)))
    yb = [2.5, 3.0, 4.0]
    pb = [0.2, 0.5, 0.3]
    @test logpdf(PrimaryConditional(bare, pb), yb) ≈
        sum(
        logpdf(PrimaryConditional(bare, pb[i]), yb[i])
            for i in eachindex(yb)
    )

    # A truncated-only pipeline dispatches to the `Truncated` methods; the
    # batched score still equals the per-record sum.
    tr = latent(truncated(primary_censored(delay, Uniform(0, 1)); upper = 10.0))
    yt = [2.5, 3.0, 4.0]
    pt = [0.2, 0.5, 0.3]
    @test logpdf(PrimaryConditional(tr, pt), yt) ≈
        sum(logpdf(PrimaryConditional(tr, pt[i]), yt[i]) for i in eachindex(yt))

    # Arbitrary interval boundaries route through the elementwise fallback;
    # still equal to the per-record sum.
    bnd = latent(
        interval_censored(
            truncated(primary_censored(delay, Uniform(0, 1)); upper = 10.0),
            [0.0, 1.0, 2.5, 5.0, 10.0]
        )
    )
    yb2 = [1.5, 3.0, 0.5]
    pb2 = [0.2, 0.4, 0.1]
    @test logpdf(PrimaryConditional(bnd, pb2), yb2) ≈
        sum(
        logpdf(PrimaryConditional(bnd, pb2[i]), yb2[i])
            for i in eachindex(yb2)
    )

    # Unequal `ys`/`primary` lengths error rather than silently broadcasting.
    @test_throws DimensionMismatch logpdf(
        PrimaryConditional(dist, [0.1]), [1.0, 2.0]
    )

    # An infeasible primary (at/after its whole interval) makes the batch
    # `-Inf`.
    @test logpdf(PrimaryConditional(dist, [2.5, 0.3]), [0.0, 5.0]) == -Inf

    # Records flooring to zero score finitely (the sub-support term is omitted).
    @test isfinite(
        logpdf(PrimaryConditional(dist, [0.2, 0.5, 0.9]), [0.0, 0.0, 0.0])
    )

    # The joint `[primary, observed]` vector form is unaffected (no `primary`).
    @test isfinite(logpdf(dist, [0.4, 3.0]))
end

@testitem "secondary conditional rand throws when bounds exclude delay" begin
    using Distributions, Random
    using CensoredDistributions: _SecondaryConditional

    # Truncation bounds that can never admit `p + delay` exhaust the bounded
    # resample and raise rather than looping forever.
    sc = _SecondaryConditional(
        Uniform(0.0, 1.0e-9), Uniform(0, 1),
        100.0, 101.0, 1.0, 0.0
    )
    @test_throws ErrorException rand(Random.default_rng(), sc)
end

@testitem "PrimaryEvent is the product of the per-record primary priors" begin
    using Distributions, Random
    using CensoredDistributions: get_primary_event

    # Heterogeneous per-record windows: the prior is the product of each
    # record's own primary event distribution.
    dists = [
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 1); upper = 8, interval = 1
        ),
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 3); upper = 12, interval = 3
        ),
    ]
    pe = PrimaryEvent(dists)
    @test length(pe) == 2
    ps = [0.4, 1.7]
    @test logpdf(pe, ps) ≈
        sum(
        logpdf(CensoredDistributions.get_primary_event(dists[i]), ps[i])
            for i in 1:2
    )
    # A draw sits inside each record's window.
    r = rand(Xoshiro(1), pe)
    @test length(r) == 2 && 0 <= r[1] <= 1 && 0 <= r[2] <= 3
    # A single-record vector still gives a valid product prior.
    @test length(PrimaryEvent(dists[1:1])) == 1
    # The scalar form extracts a single distribution's primary event.
    @test PrimaryEvent(dists[1]) == CensoredDistributions.get_primary_event(
        dists[1]
    )
    @test PrimaryEvent(dists[2]) == CensoredDistributions.get_primary_event(
        dists[2]
    )
end

@testitem "batched PrimaryConditional sums the per-record conditional" begin
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional

    dists = [
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 1); upper = 8, interval = 1
        ),
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 3); upper = 12, interval = 3
        ),
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 2); upper = 10, interval = 2
        ),
    ]
    ys = [0.0, 6.0, 4.0]
    ps = [0.3, 1.2, 0.8]

    bc = PrimaryConditional(dists, ps)
    @test length(bc) == 3
    @test eltype(bc) == Float64
    # Batched multivariate logpdf equals the sum of the scalar conditionals.
    @test logpdf(bc, ys) ≈
        sum(logpdf(PrimaryConditional(dists[i], ps[i]), ys[i]) for i in 1:3)
    # `rand` draws one observed delay per record.
    r = rand(Xoshiro(3), bc)
    @test length(r) == 3 && all(isfinite, r)
    # The scalar kernel still scores a single record.
    @test isfinite(logpdf(PrimaryConditional(dists[1], 0.3), 3.0))
    # Unequal lengths error at construction and at scoring.
    @test_throws DimensionMismatch PrimaryConditional(dists, [0.1, 0.2])
    @test_throws DimensionMismatch logpdf(bc, [1.0, 2.0])
end

@testitem "primary-conditional fails loud on an unsupported inner dist" begin
    using Distributions
    using CensoredDistributions: PrimaryConditional

    # A wrapper that changes the delay density has no defined
    # primary-conditional; it raises an explanatory ArgumentError, not a
    # MethodError.
    @test_throws ArgumentError logpdf(
        PrimaryConditional([LogNormal(1.5, 0.75)], [0.5]), [3.0]
    )
end

@testitem "scalar PrimaryConditional exposes the Distributions interface" begin
    using ConvolvedDistributions: get_dist
    using CensoredDistributions: latent
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional, get_dist

    delay = LogNormal(1.5, 0.75)
    # A bare primary-censored conditional is the delay shifted by the primary,
    # so it carries the full continuous interface (the pipeline form scores via
    # `logpdf`).
    sc = PrimaryConditional(primary_censored(delay, Uniform(0, 1)), 0.3)
    @test isfinite(logpdf(sc, 3.0))
    @test pdf(sc, 3.0) ≈ exp(logpdf(sc, 3.0))
    @test 0 <= cdf(sc, 3.0) <= 1
    @test logcdf(sc, 3.0) ≈ log(cdf(sc, 3.0)) atol = 1.0e-8
    @test ccdf(sc, 3.0) ≈ 1 - cdf(sc, 3.0)
    @test logccdf(sc, 3.0) ≈ log(ccdf(sc, 3.0)) atol = 1.0e-8
    @test quantile(sc, 0.5) > 0.3
    @test mean(sc) ≈ 0.3 + mean(delay)
    @test rand(Xoshiro(1), sc) > 0.3
    @test minimum(sc) ≈ 0.3
    @test maximum(sc) == Inf
    @test insupport(sc, 3.0)
    @test length(params(sc)) >= 1

    # The interval/truncation pipeline form scores via `logpdf`/`rand`; the
    # closed-form-only methods raise explicit errors, not bare MethodErrors.
    dic_pc = double_interval_censored(
        delay, Uniform(0, 1); upper = 10, interval = 1
    )
    pc = PrimaryConditional(dic_pc, 0.4)
    @test isfinite(logpdf(pc, 3.0))
    @test rand(Xoshiro(1), pc) > 0.4
    @test_throws ArgumentError cdf(pc, 3.0)
    @test_throws ArgumentError quantile(pc, 0.5)
    @test_throws ArgumentError mean(pc)

    # `get_dist` reaches the bare continuous delay through the latent wrapper.
    @test get_dist(latent(primary_censored(delay, Uniform(0, 1)))) == delay
end

@testitem "batched PrimaryConditional is a full multivariate distribution" begin
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional, PrimaryEvent

    dists = [
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 1); upper = 8, interval = 1
        ),
        double_interval_censored(
            LogNormal(1.5, 0.75), Uniform(0, 3); upper = 12, interval = 3
        ),
    ]
    ps = rand(Xoshiro(1), PrimaryEvent(dists))
    pc = PrimaryConditional(dists, ps)

    # rand/logpdf/pdf/length/insupport all behave as a multivariate
    # distribution.
    @test length(pc) == 2
    draw = rand(Xoshiro(2), pc)
    @test length(draw) == 2
    @test logpdf(pc, [2.0, 3.0]) isa Real
    @test pdf(pc, [2.0, 3.0]) ≈ exp(logpdf(pc, [2.0, 3.0]))
    @test insupport(pc, draw)
    # A wrong-length vector is out of support rather than an error.
    @test !insupport(pc, [2.0])
end

@testitem "latent scalar no-primary draw and rand sampling paths" begin
    using CensoredDistributions: latent, marginal
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional

    delay = LogNormal(1.5, 0.75)
    ld = latent(primary_censored(delay, Uniform(0, 1)))

    # With a `primary` each scalar method returns a finite/in-range value.
    @test isfinite(logpdf(PrimaryConditional(ld, 0.4), 3.0))
    @test isfinite(pdf(PrimaryConditional(ld, 0.4), 3.0))
    @test 0 <= cdf(PrimaryConditional(ld, 0.4), 3.0) <= 1
    @test isfinite(logcdf(PrimaryConditional(ld, 0.4), 3.0))
    @test 0 <= ccdf(PrimaryConditional(ld, 0.4), 3.0) <= 1
    @test isfinite(logccdf(PrimaryConditional(ld, 0.4), 3.0))
    @test isfinite(quantile(PrimaryConditional(ld, 0.4), 0.5))
    # The observed-only draw is just `rand` on the joint record or the
    # conditional.
    @test rand(Xoshiro(1), ld).observed isa Real
    @test rand(PrimaryConditional(ld, 0.3)) isa Real

    # Joint and batched draws return labelled records.
    r = rand(Xoshiro(1), ld)
    @test r isa NamedTuple && Set(keys(r)) == Set((:primary, :observed))
    @test length(rand(Xoshiro(1), ld, 3)) == 3
    @test length(rand(ld, 2)) == 2

    # `marginal` inverts `latent`.
    @test marginal(ld) == primary_censored(delay, Uniform(0, 1))
    @test marginal(delay) == delay
end

@testitem "latent + conditional interface methods" begin
    using CensoredDistributions: latent
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional, _unwrap_primary_censored

    delay = LogNormal(1.5, 0.75)
    dic = double_interval_censored(
        delay, Uniform(0, 3); upper = 10, interval = 1
    )
    tr = truncated(primary_censored(delay, Uniform(0, 3)); upper = 10)
    bnd = interval_censored(
        truncated(primary_censored(delay, Uniform(0, 1)); upper = 10.0),
        [0.0, 1.0, 2.5, 5.0, 10.0]
    )

    # `_SecondaryConditional` support: min/max and the interval `insupport`.
    pc = PrimaryConditional(dic, 0.4)
    @test minimum(pc) == 0.0
    @test maximum(pc) == 9.0
    @test insupport(pc, 3.0)
    @test !insupport(pc, 100.0)

    # The truncated-only (continuous) conditional: `insupport(::Nothing, ...)`
    # and the `_floor_observed(::Nothing, total)` draw.
    pct = PrimaryConditional(tr, 0.4)
    @test insupport(pct, 3.0)
    @test !insupport(pct, 100.0)
    @test rand(Xoshiro(1), pct) > 0.4

    # A scalar boundaries-interval logpdf hits
    # `_interval_bounds(boundaries, y)`.
    @test isfinite(logpdf(PrimaryConditional(latent(bnd), 0.2), 3.0))

    # `_unwrap_primary_censored` rejects an unwrapped distribution.
    @test_throws ArgumentError _unwrap_primary_censored(LogNormal(1.0, 1.0))

    # The batched `Truncated`-only method (continuous, no interval).
    batched_tr = PrimaryConditional(latent(tr), [0.3, 0.5])
    @test logpdf(batched_tr, [2.0, 3.0]) isa Real

    # `Latent` distribution interface and the multi-draw `rand`.
    ld = latent(dic)
    @test length(ld) == 2
    @test eltype(typeof(ld)) <: Real
    @test length(params(ld)) >= 1
    @test length(rand(Xoshiro(2), ld, 3)) == 3
    @test length(rand(ld, 2)) == 2

    # `PrimaryConditional` element type, and the scalar density given a primary.
    @test eltype(typeof(pc)) <: Real
    @test isfinite(logpdf(PrimaryConditional(ld, 0.4), 3.0))
end

# The parameter-gradient marginal==latent equivalence needs `using ForwardDiff`,
# so it lives in the AD environment at `test/ad/latent_ad.jl`; the scalar and
# batched conditional gradients are also covered by the `Latent` scenarios in
# `test/ADFixtures`.

@testitem "truncated latent rand matches marginal, tight windows" begin
    using CensoredDistributions: latent, marginal
    using Distributions, Random, Statistics

    delay = LogNormal(1.0, 0.5)
    pe = Uniform(0.0, 3.0)
    dic = double_interval_censored(
        delay, pe; lower = 2.0, upper = 5.0, interval = 1
    )
    ld = latent(dic)

    draws = rand(MersenneTwister(123), ld, 80_000)
    obs = [r.observed for r in draws]
    prim = [r.primary for r in draws]

    for y in 2.0:1.0:4.0
        @test isapprox(
            count(==(y), obs) / length(obs), pdf(marginal(ld), y);
            atol = 8.0e-3
        )
    end
    @test all(r -> 2.0 <= r.observed < 5.0, draws)

    # Tight truncation selects earlier primaries (`mean(ld)[1] < mean(pe)`).
    mp = mean(ld)
    @test mp[1] < mean(pe) - 0.1
    @test isapprox(mp[1], mean(prim); rtol = 2.0e-2)
    @test median(ld)[1] < median(pe) - 0.1

    # Primary prior extending beyond `upper` must still sample jointly cleanly.
    dic_tight = double_interval_censored(
        delay, Uniform(0.0, 6.0); upper = 3.0, interval = 1
    )
    draws_tight = rand(MersenneTwister(42), latent(dic_tight), 200)
    @test all(
        r -> 0.0 <= r.primary < 3.0 && 0.0 <= r.observed < 3.0, draws_tight
    )
end

@testitem "latent keeps wrapped delays, negative support, solver method" begin
    using ConvolvedDistributions: get_dist
    using CensoredDistributions: latent, marginal
    using ConvolvedDistributions: NumericSolver, GaussLegendre
    using Distributions
    using CensoredDistributions: PrimaryConditional, get_dist, _conditional

    # 1. Wrapped delay inside PrimaryCensored must NOT be stripped.
    wrapped = truncated(Normal(4.0, 1.5); lower = 0.0)
    dic_w = double_interval_censored(
        wrapped, Uniform(0, 1); upper = 10.0, interval = 1.0
    )
    ld_w = latent(dic_w)
    @test get_dist(ld_w) === wrapped
    @test get_dist(PrimaryConditional(dic_w, 0.5)) === wrapped
    @test get_dist(PrimaryConditional(ld_w, 0.5)) === wrapped
    # Negative delay region stays -Inf even with Normal base.
    @test logpdf(
        PrimaryConditional(primary_censored(wrapped, Uniform(0, 1)), 0.5),
        0.2
    ) == -Inf
    ps = range(0.0, 1.0; length = 20_000)
    vals_w = map(
        p -> pdf(Uniform(0, 1), p) * pdf(PrimaryConditional(dic_w, p), 0.0), ps
    )
    int_w = sum((vals_w[1:(end - 1)] .+ vals_w[2:end]) ./ 2) * step(ps)
    @test isapprox(int_w, pdf(marginal(ld_w), 0.0); atol = 1.0e-8)

    # 2. Negative-support delay (e.g. Normal) with lower=0 and negative bins.
    neg_trunc = double_interval_censored(
        Normal(2.0, 1.0), Uniform(0, 1);
        lower = 0.0, upper = 10.0, interval = 1.0
    )
    vals_neg = map(
        p -> pdf(Uniform(0, 1), p) * pdf(PrimaryConditional(neg_trunc, p), 1.0),
        ps
    )
    int_neg = sum((vals_neg[1:(end - 1)] .+ vals_neg[2:end]) ./ 2) * step(ps)
    @test isapprox(int_neg, pdf(marginal(neg_trunc), 1.0); atol = 1.0e-8)

    neg_untrunc = double_interval_censored(
        Normal(2.0, 1.0), Uniform(0, 1); interval = 1.0
    )
    vals_u = map(
        p -> pdf(Uniform(0, 1), p) *
            pdf(PrimaryConditional(neg_untrunc, p), -1.0),
        ps
    )
    int_u = sum((vals_u[1:(end - 1)] .+ vals_u[2:end]) ./ 2) * step(ps)
    @test isapprox(int_u, pdf(marginal(neg_untrunc), -1.0); atol = 1.0e-8)

    # 3. Solver method is preserved through `_SecondaryConditional` and nested
    #    Truncated merges.
    num_method = NumericSolver(GaussLegendre(; n = 2))
    dic_num = double_interval_censored(
        LogNormal(1.5, 0.75), Uniform(0, 1); upper = 10.0, interval = 1.0,
        method = num_method
    )
    sc_num = _conditional(dic_num, 0.3)
    @test sc_num.method === num_method

    tr2 = truncated(
        truncated(
            primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1)); lower = 2.0
        );
        upper = 8.0
    )
    meta_tr2 = CensoredDistributions._unwrap_primary_censored(tr2)
    @test (meta_tr2.lower, meta_tr2.upper) == (2.0, 8.0)
end

@testitem "secondary conditional support, boundaries and tails" begin
    using CensoredDistributions: latent
    using Distributions, Random
    using CensoredDistributions: PrimaryConditional

    delay = LogNormal(1.5, 0.75)
    # 1. Interval-censored min/max/insupport/rand consistency.
    dic_int = double_interval_censored(
        delay, Uniform(0, 1); upper = 10.0, interval = 1.0
    )
    sc_int = PrimaryConditional(dic_int, 0.7)
    @test minimum(sc_int) == 0.0
    @test maximum(sc_int) == 9.0
    @test insupport(sc_int, 0.0)
    @test !insupport(sc_int, 10.0)
    @test isfinite(logpdf(sc_int, 0.0))
    @test logpdf(sc_int, 10.0) == -Inf
    draws_int = rand(MersenneTwister(1), sc_int, 500)
    @test all(
        x -> minimum(sc_int) <= x <= maximum(sc_int) && isfinite(
            logpdf(sc_int, x)
        ),
        draws_int
    )

    # Insupport checks p for both interval and truncated-only pipelines.
    sc_hi = PrimaryConditional(dic_int, 2.5)
    @test !insupport(sc_hi, 1.0)
    @test logpdf(sc_hi, 1.0) == -Inf

    tr_only = truncated(
        primary_censored(delay, Uniform(0, 1));
        lower = 2.0, upper = 10.0
    )
    sc_cont = PrimaryConditional(tr_only, 2.5)
    @test minimum(sc_cont) == 2.5
    @test !insupport(sc_cont, 2.2)
    @test logpdf(sc_cont, 2.2) == -Inf

    # 2. Arbitrary boundaries rand never returns NaN when upper == Inf.
    bnd = interval_censored(
        primary_censored(delay, Uniform(0, 1)),
        [0.0, 1.0, 2.5, 5.0]
    )
    sc_bnd = PrimaryConditional(bnd, 0.5)
    draws_bnd = rand(MersenneTwister(7), sc_bnd, 200)
    @test all(!isnan, draws_bnd)
    @test all(x -> isfinite(logpdf(sc_bnd, x)), draws_bnd)
    draws_lat_bnd = [
        rand(MersenneTwister(i), latent(bnd)).observed for i in 1:100
    ]
    @test all(!isnan, draws_lat_bnd)

    # 3. Far-tail underflow matches between scalar and batched logpdf.
    ld = latent(dic_int)
    @test logpdf(
        PrimaryConditional(ld, [0.5]), [190.0]
    ) == logpdf(PrimaryConditional(ld, 0.5), 190.0)
    @test logpdf(PrimaryConditional(ld, [0.5]), [190.0]) == -Inf
end

@testitem "Latent, PrimaryConditional, PrimaryEvent validation" begin
    using CensoredDistributions: latent, marginal
    using Distributions
    using CensoredDistributions: PrimaryConditional

    delay = LogNormal(1.5, 0.75)
    pc = primary_censored(delay, Uniform(0, 1))
    ld = latent(pc)

    # Idempotent latent wrapping.
    @test latent(ld) === ld
    @test marginal(latent(ld)) === pc

    # Reject non-primary-censored inputs with ArgumentError (not MethodError).
    @test_throws ArgumentError latent(Normal(0, 1))
    @test_throws ArgumentError latent(
        interval_censored(LogNormal(1.0, 0.5), 1.0)
    )
    @test_throws ArgumentError PrimaryConditional(
        interval_censored(LogNormal(1.0, 0.5), 1.0), 0.5
    )
    @test_throws ArgumentError PrimaryEvent(Normal(0, 1))

    # Latent vector length check and insupport for vector / NamedTuple.
    @test_throws DimensionMismatch logpdf(ld, [0.5])
    @test_throws DimensionMismatch logpdf(ld, [0.5, 2.0, 99.0])
    @test insupport(ld, [0.5, 2.0])
    @test !insupport(ld, [1.5, 2.0])
    @test !insupport(ld, [0.5, 0.2])
    @test insupport(ld, (primary = 0.5, observed = 2.0))
    @test !insupport(ld, (primary = 0.5, observed = 0.2))
end
