# Interop: the censoring wrappers accept any inner delay with a generic
# cdf/logcdf/minimum/maximum, including ModifiedDistributions laws and a
# ComposedDistributions chain marginal. Each censored CDF is checked against an
# independent reference: the inner CDF averaged over the primary window by a
# fine midpoint rule.

@testsnippet InteropHelpers begin
    using Distributions
    using Statistics: mean
    using ModifiedDistributions: ModifiedDistributions, affine, gate, modify,
        occurrence_probability, thin, weight

    # P(P + S <= x) for P ~ Uniform(a, b), by a 4000-point midpoint rule.
    function window_cdf(inner, x; a = 0.0, b = 1.0, n = 4000)
        h = (b - a) / n
        return sum(cdf(inner, x - (a + (i - 0.5) * h)) for i in 1:n) / n
    end

    const BASE = LogNormal(1.0, 0.5)
    const MODIFIED_LAWS = [
        "weight" => weight(BASE, 2.0),
        "thin" => thin(BASE, 0.7),
        "affine" => affine(BASE; shift = 1.0, scale = 2.0),
        "modify" => modify(BASE, 0.5),
        "gate (defective)" => gate(Weibull(1.5, 2.0), 1.0, 3.0),
    ]
end

@testitem "primary censoring a Modified law: window-averaged cdf" setup = [
    InteropHelpers,
] begin
    for (name, m) in MODIFIED_LAWS
        pc = primary_censored(m, Uniform(0.0, 1.0))
        for x in (0.5, 2.0, 3.5, 6.0, 12.0)
            @test cdf(pc, x) ≈ window_cdf(m, x) atol = 1.0e-6
        end
        # The censored law keeps the inner law's total mass: one for a proper
        # law, the occurrence probability for a defective one.
        @test cdf(pc, 1.0e4) ≈ occurrence_probability(m) atol = 1.0e-6
        @test isfinite(logpdf(pc, 3.5))
    end
end

@testitem "interval censoring a Modified law keeps its total mass" setup = [
    InteropHelpers,
] begin
    for (name, m) in MODIFIED_LAWS
        occ = occurrence_probability(m)
        ic = interval_censored(m, 1.0)
        @test sum(pdf.(ic, 0.0:1.0:400.0)) ≈ occ atol = 1.0e-6
        dic = double_interval_censored(m, Uniform(0, 1); interval = 1)
        @test sum(pdf.(dic, 0.0:1.0:400.0)) ≈ occ atol = 1.0e-6
        # Each interval's mass is the difference of the window-averaged cdf.
        for k in (1.0, 3.0, 5.0)
            mass = window_cdf(m, k + 1) - window_cdf(m, k)
            @test pdf(dic, k) ≈ mass atol = 1.0e-6
        end
    end
end

@testitem "truncation normalises a censored Modified law" setup = [
    InteropHelpers,
] begin
    for (name, m) in MODIFIED_LAWS
        dic = double_interval_censored(
            m, Uniform(0, 1); upper = 10, interval = 1
        )
        masses = pdf.(dic, 0.0:1.0:9.0)
        @test sum(masses) ≈ 1.0 atol = 1.0e-10
        # Truncation rescales by the censored mass below the bound.
        z = window_cdf(m, 10.0)
        window = window_cdf(m, 4.0) - window_cdf(m, 3.0)
        @test masses[4] ≈ window / z atol = 1.0e-6
        trunc_pc = truncated(primary_censored(m, Uniform(0.0, 1.0)); upper = 10)
        @test cdf(trunc_pc, 10.0) ≈ 1
    end
end

@testitem "transparent Modified wrappers censor like their base law" setup = [
    InteropHelpers,
] begin
    # `weight` scales the likelihood and `thin` the forward count; neither
    # changes the delay law, so the censored law is the base law's.
    ref = double_interval_censored(
        BASE, Uniform(0, 1); upper = 10, interval = 1
    )
    for m in (weight(BASE, 2.0), thin(BASE, 0.7))
        dic = double_interval_censored(
            m, Uniform(0, 1); upper = 10, interval = 1
        )
        @test pdf.(dic, 0.0:1.0:9.0) ≈ pdf.(ref, 0.0:1.0:9.0) atol = 1.0e-12
    end
end

@testitem "censoring a Composed chain marginal" setup = [InteropHelpers] begin
    using ComposedDistributions: Sequential, observed_distribution
    using QuadGK: quadgk

    od = observed_distribution(Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4)))
    pc = primary_censored(od, Uniform(0.0, 1.0))
    for x in (1.0, 3.0, 5.0, 9.0)
        @test cdf(pc, x) ≈ window_cdf(od, x) atol = 1.0e-6
    end
    dic = double_interval_censored(od, Uniform(0, 1); upper = 15, interval = 1)
    @test sum(pdf.(dic, 0.0:1.0:14.0)) ≈ 1.0 atol = 1.0e-10
    @test isinteger(quantile(dic, 0.5))
    @test 0 <= rand(dic) < 15

    # A defective step makes the chain defective: the censored masses keep
    # its occurrence probability, and truncation still normalises.
    od_def = observed_distribution(
        Sequential(gate(Weibull(1.5, 2.0), 1.0, 3.0), Gamma(2.0, 1.0))
    )
    occ = occurrence_probability(od_def)
    @test occ < 1
    # Average the closed form of the second step and the window over the first,
    # whose density has kinks where the gate starts and ends.
    first_step = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    second = primary_censored(Gamma(2.0, 1.0), Uniform(0.0, 1.0))
    pc_def = primary_censored(od_def, Uniform(0.0, 1.0))
    for x in (2.0, 3.0, 5.0, 8.0)
        breaks = sort(unique(clamp.([0, 1, 3, x - 1, x], 0, x)))
        exact = first(
            quadgk(w -> pdf(first_step, w) * cdf(second, x - w), breaks...)
        )
        @test cdf(pc_def, x) ≈ exact atol = 5.0e-6
    end
    @test sum(
        pdf.(
            double_interval_censored(
                od_def, Uniform(0, 1); interval = 1
            ), 0.0:1.0:400.0
        )
    ) ≈ occ atol = 5.0e-6
    @test sum(
        pdf.(
            double_interval_censored(
                od_def, Uniform(0, 1); upper = 20, interval = 1
            ), 0.0:1.0:19.0
        )
    ) ≈ 1.0 atol = 1.0e-10
end

@testitem "IntervalCensored is a discrete law with an inclusive CDF" setup = [
    InteropHelpers,
] begin
    using Random
    d = Gamma(2.0, 1.0)
    ic = interval_censored(d, 1.0)
    @test Distributions.value_support(typeof(ic)) === Discrete

    # cdf(ic, x) = P(Y <= x): the sum of the masses at the interval starts up
    # to x, which is the underlying cdf at the end of x's interval.
    for x in (0.0, 0.3, 2.0, 4.7)
        mass_to_x = sum(pdf(ic, k) for k in 0.0:1.0:floor(x))
        @test cdf(ic, x) ≈ mass_to_x atol = 1.0e-12
        @test cdf(ic, x) ≈ cdf(d, floor(x) + 1)
    end
    b = [0.0, 2.0, 5.0, 8.0]
    icb = interval_censored(d, b)
    @test cdf(icb, 3.0) ≈ pdf(icb, 0.0) + pdf(icb, 2.0)
    @test cdf(icb, 3.0) ≈ cdf(d, 5.0)
    # Monte Carlo agrees with the inclusive CDF.
    draws = rand(Xoshiro(20261214), ic, 200_000)
    @test mean(draws .<= 2.0) ≈ cdf(ic, 2.0) atol = 5.0e-3

    # The quantile is the CDF's left inverse: cdf(q - w) <= p <= cdf(q).
    for p in (0.1, 0.5, 0.9)
        q = quantile(ic, p)
        @test cdf(ic, q - 1.0) <= p <= cdf(ic, q)
    end

    # Discrete laws score through their pmf under a Modified affine wrapper,
    # without a continuous change-of-variables Jacobian.
    @test logpdf(affine(ic; shift = 0.0, scale = 1.0), 3.0) ≈ logpdf(ic, 3.0)

    # Truncating the discrete law normalises over its atoms.
    @test sum(pdf.(truncated(ic; upper = 4.0), 0.0:1.0:4.0)) ≈ 1.0
    @test sum(pdf.(truncated(ic; lower = 2.0), 0.0:1.0:80.0)) ≈ 1.0
end

@testitem "censored laws forward a defective delay's occurrence" setup = [
    InteropHelpers,
] begin
    g = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    occ = occurrence_probability(g)
    @test occ < 1
    @test occurrence_probability(primary_censored(g, Uniform(0.0, 1.0))) ≈ occ
    @test occurrence_probability(interval_censored(g, 1.0)) ≈ occ
    @test occurrence_probability(
        double_interval_censored(
            g, Uniform(0, 1); interval = 1
        )
    ) ≈ occ
    # Truncation normalises, so the truncated law is proper.
    @test occurrence_probability(
        double_interval_censored(
            g, Uniform(0, 1); upper = 10, interval = 1
        )
    ) == 1
    @test occurrence_probability(primary_censored(BASE, Uniform(0.0, 1.0))) == 1
end

@testitem "batch draws of a censored defective delay keep missing" setup = [
    InteropHelpers,
] begin
    using Random
    g = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    occ = occurrence_probability(g)
    for d in (
            primary_censored(g, Uniform(0.0, 1.0)),
            interval_censored(g, 1.0),
            double_interval_censored(g, Uniform(0, 1); interval = 1),
        )
        draws = rand(Xoshiro(1), d, 20_000)
        @test eltype(draws) == Union{Missing, Float64}
        @test count(ismissing, draws) / 20_000 ≈ 1 - occ atol = 0.02
    end
    # Truncation to a finite window never draws `missing`.
    dt = double_interval_censored(g, Uniform(0, 1); upper = 10, interval = 1)
    @test all(x -> !ismissing(x) && 0 <= x < 10, rand(Xoshiro(2), dt, 1000))
    # A proper delay keeps a concrete Float64 batch.
    @test rand(Xoshiro(3), interval_censored(BASE, 1.0), 5) isa Vector{Float64}
    pc_base = primary_censored(BASE, Uniform(0.0, 1.0))
    @test rand(Xoshiro(3), pc_base, 5) isa Vector{Float64}
end

@testitem "arbitrary boundaries keep tail mass on the end boundaries" setup = [
    InteropHelpers,
] begin
    using Random
    d = Normal(4, 2)
    b = [0.0, 2.0, 5.0, 8.0]
    ic = interval_censored(d, b)
    atoms = pdf.(ic, b)
    @test atoms ≈ [
        cdf(
            d, 2.0
        ), cdf(d, 5.0) - cdf(d, 2.0), cdf(d, 8.0) - cdf(d, 5.0), ccdf(d, 8.0),
    ]
    @test sum(atoms) ≈ 1.0
    @test pdf(ic, b) ≈ atoms
    @test cdf.(ic, b) ≈ cumsum(atoms)
    @test (minimum(ic), maximum(ic)) == (0.0, 8.0)
    # rand puts the tails on the same atoms.
    draws = rand(Xoshiro(7), ic, 100_000)
    @test all(in(b), draws)
    @test [mean(draws .== x) for x in b] ≈ atoms atol = 5.0e-3
    # A defective law keeps its occurrence probability over the atoms.
    g = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    icg = interval_censored(g, [0.0, 1.0, 2.0, 4.0])
    @test sum(pdf.(icg, [0.0, 1.0, 2.0, 4.0])) ≈ occurrence_probability(g)
    @test cdf(icg, 10.0) ≈ occurrence_probability(g)
end

@testitem "censored_logmass is the log window mass of a censored law" setup = [
    InteropHelpers,
] begin
    using CensoredDistributions: censored_logmass
    d = primary_censored(Gamma(2.0, 1.5), Uniform(0.0, 1.0))
    for (l, u) in ((0.0, 1.0), (1.0, 3.0), (2.5, 7.0), (5.0, 20.0))
        @test censored_logmass(d, l, u) ≈ log(cdf(d, u) - cdf(d, l))
    end
    # Empty and reversed windows carry no mass.
    @test censored_logmass(d, 3.0, 3.0) == -Inf
    @test censored_logmass(d, 4.0, 2.0) == -Inf
    # An open upper end is the survival function for a proper delay.
    @test censored_logmass(d, 2.0, Inf) ≈ logccdf(d, 2.0)
    @test censored_logmass(d, -Inf, Inf) ≈ 0.0 atol = 1.0e-12
    # Far in the upper tail the cdf difference rounds to zero; the survival
    # difference keeps it.
    @test isfinite(censored_logmass(d, 60.0, 61.0))
    tail_mass = ccdf(d, 60.0) - ccdf(d, 61.0)
    @test censored_logmass(d, 60.0, 61.0) ≈ log(tail_mass) rtol = 1.0e-6

    # A defective delay: an open upper end is the occurrence probability less
    # the cdf, not the survival function (which counts never-occurring mass).
    g = primary_censored(gate(Weibull(1.5, 2.0), 1.0, 3.0), Uniform(0.0, 1.0))
    occ = occurrence_probability(g)
    @test censored_logmass(g, 2.0, Inf) ≈ log(occ - cdf(g, 2.0))
    @test censored_logmass(g, 2.0, Inf) < logccdf(g, 2.0)
    @test censored_logmass(g, -Inf, Inf) ≈ log(occ)
    @test censored_logmass(g, 1.0, 3.0) ≈ log(cdf(g, 3.0) - cdf(g, 1.0))
end

@testitem "primary_event_on re-supports a primary event on a window" setup = [
    InteropHelpers,
] begin
    using CensoredDistributions: primary_event_on
    u = primary_event_on(Uniform(0.0, 1.0), 2.0, 5.0)
    @test u == Uniform(2.0, 5.0)
    et = primary_event_on(ExponentiallyTilted(0.0, 1.0, 1.5), 2.0, 3.0)
    @test (minimum(et), maximum(et), et.r) == (2.0, 3.0, 1.5)
    @test_throws ArgumentError primary_event_on(Exponential(1.0), 0.0, 1.0)
    # A record's window feeds straight into primary censoring.
    d = primary_censored(
        Gamma(2.0, 1.0), primary_event_on(Uniform(0, 1), 0.0, 3.0)
    )
    @test cdf(d, 4.0) ≈ cdf(
        primary_censored(Gamma(2.0, 1.0), Uniform(0.0, 3.0)), 4.0
    )
end

@testitem "arbitrary boundaries expose their atoms as the support" setup = [
    InteropHelpers,
] begin
    b = [0.0, 2.0, 5.0, 8.0]
    ic = interval_censored(Normal(4, 2), b)
    @test support(ic) == b
    @test sum(pdf.(ic, support(ic))) ≈ 1.0
    ic_reg = interval_censored(Normal(4, 2), 0.5)
    @test CensoredDistributions.interval_width(ic_reg) == 0.5
    @test CensoredDistributions.is_regular_intervals(ic_reg)
end

@testitem "a first interval that starts the support keeps its mass" setup = [
    InteropHelpers,
] begin
    using Random: MersenneTwister
    # Regression: a delay on [0.5, Inf) censored to [0, 1) scored -Inf at 0
    # although the interval holds mass, so the law's own draws scored -Inf.
    a = affine(Gamma(2, 1); shift = 0.5)
    mass = cdf(a, 1.0) - cdf(a, 0.0)
    @test mass > 0.09
    for ic in (
            interval_censored(a, 1.0),
            interval_censored(a, [0.0, 1.0, 2.0, 4.0]),
        )
        @test insupport(ic, 0.0)
        @test pdf(ic, 0.0) ≈ mass
        @test logpdf(ic, 0.0) ≈ log(mass)
        @test logpdf(ic, [0.0, 1.0])[1] ≈ log(mass)
        @test all(isfinite, logpdf.(ic, rand(MersenneTwister(1), ic, 200)))
    end
    # Intervals wholly outside the inner support stay outside it.
    ic = interval_censored(affine(Gamma(2, 1); shift = 1.5), 1.0)
    @test !insupport(ic, 0.0)
    @test logpdf(ic, 0.0) == -Inf
    @test insupport(ic, 1.0)
    bounded = interval_censored(Uniform(0.0, 2.5), 1.0)
    @test insupport(bounded, 2.0)
    @test !insupport(bounded, 3.0)
    @test !insupport(bounded, -1.0)
end

@testitem "censoring a gated delay keeps occurrence and missing draws" setup = [
    InteropHelpers,
] begin
    using Random: MersenneTwister
    using CensoredDistributions: ConvolvedDistributions
    g = gate(Gamma(2, 1), 0.0, 3.0)
    occ = occurrence_probability(g)
    @test occ ≈ 0.8 atol = 0.01
    for d in (
            primary_censored(g, Uniform(0, 1)), interval_censored(g, 1.0),
            interval_censored(g, [0.0, 1.0, 2.0, 4.0]),
        )
        @test ConvolvedDistributions.occurrence_probability(d) ≈ occ
    end
    for ic in (
            interval_censored(g, 1.0),
            interval_censored(g, [0.0, 1.0, 2.0, 4.0]),
        )
        draws = rand(MersenneTwister(2), ic, 400)
        @test any(ismissing, draws)
        @test all(x -> ismissing(x) || insupport(ic, x), draws)
        @test count(ismissing, draws) / 400 ≈ 1 - occ atol = 0.06
        scalar = [rand(MersenneTwister(k), ic) for k in 1:50]
        @test any(ismissing, scalar)
    end
end

@testitem "censored cdf of a defective law sums its masses" setup = [
    InteropHelpers,
] begin
    # More than half the mass occurs, so the CDF is read from both tails.
    law = gate(Weibull(1.5, 2.0), 1.0, 6.0)
    days = 0:60
    for lower in (nothing, 1), upper in (nothing, 20)
        d = double_interval_censored(
            law, Uniform(0, 1); lower, upper, interval = 1
        )
        summed = cumsum(pdf.(d, days))
        @test cdf.(d, days) ≈ summed atol = 1.0e-9
        @test cdf(d, collect(days)) ≈ summed atol = 1.0e-9
    end
end

@testitem "a primary-censored law reports its parameters' number type" setup = [
    InteropHelpers,
] begin
    # Wrapped laws hold their parameters a level down.
    x = big(1.0)
    laws = (
        LogNormal(x, 0.5), gate(LogNormal(x, 0.5), 1.0, 3.0),
        affine(LogNormal(1.0, 0.5); shift = x),
        thin(LogNormal(1.0, 0.5), x / 2),
    )
    for law in laws
        pc = primary_censored(law, Uniform(0.0, 1.0))
        @test Distributions.partype(pc) == BigFloat
        @test Distributions.partype(truncated(pc; upper = 5.0)) == BigFloat
    end
    single = primary_censored(Erlang(2, 1.5f0), Uniform(0.0f0, 1.0f0))
    @test Distributions.partype(single) == Float32
end
