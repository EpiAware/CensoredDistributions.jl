# Interop: the censoring wrappers accept any inner delay with a generic
# cdf/logcdf/minimum/maximum, including ModifiedDistributions laws and a
# ComposedDistributions chain marginal. Each censored CDF is checked against an
# independent reference: the inner CDF averaged over the primary window by a
# fine midpoint rule.

@testsnippet InteropHelpers begin
    using Distributions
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

@testitem "primary censoring a Modified law matches the window-averaged cdf" setup = [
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
        dic = double_interval_censored(m; interval = 1)
        @test sum(pdf.(dic, 0.0:1.0:400.0)) ≈ occ atol = 1.0e-6
        # Each interval's mass is the difference of the window-averaged cdf.
        for k in (1.0, 3.0, 5.0)
            @test pdf(dic, k) ≈ window_cdf(m, k + 1) - window_cdf(m, k) atol = 1.0e-6
        end
    end
end

@testitem "truncation normalises a censored Modified law, defective or not" setup = [
    InteropHelpers,
] begin
    for (name, m) in MODIFIED_LAWS
        dic = double_interval_censored(m; upper = 10, interval = 1)
        masses = pdf.(dic, 0.0:1.0:9.0)
        @test sum(masses) ≈ 1.0 atol = 1.0e-10
        # Truncation rescales by the censored mass below the bound.
        z = window_cdf(m, 10.0)
        @test masses[4] ≈ (window_cdf(m, 4.0) - window_cdf(m, 3.0)) / z atol = 1.0e-6
        @test cdf(truncated(primary_censored(m, Uniform(0.0, 1.0)); upper = 10), 10.0) ≈ 1
    end
end

@testitem "transparent Modified wrappers censor like their base law" setup = [
    InteropHelpers,
] begin
    # `weight` scales the likelihood and `thin` the forward count; neither
    # changes the delay law, so the censored law is the base law's.
    ref = double_interval_censored(BASE; upper = 10, interval = 1)
    for m in (weight(BASE, 2.0), thin(BASE, 0.7))
        dic = double_interval_censored(m; upper = 10, interval = 1)
        @test pdf.(dic, 0.0:1.0:9.0) ≈ pdf.(ref, 0.0:1.0:9.0) atol = 1.0e-12
    end
end

@testitem "censoring a Composed chain marginal" setup = [InteropHelpers] begin
    using ComposedDistributions: Sequential, observed_distribution

    od = observed_distribution(Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4)))
    pc = primary_censored(od, Uniform(0.0, 1.0))
    for x in (1.0, 3.0, 5.0, 9.0)
        @test cdf(pc, x) ≈ window_cdf(od, x) atol = 1.0e-6
    end
    dic = double_interval_censored(od; upper = 15, interval = 1)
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
    @test sum(pdf.(double_interval_censored(od_def; interval = 1), 0.0:1.0:400.0)) ≈ occ atol = 1.0e-6
    @test sum(pdf.(double_interval_censored(od_def; upper = 20, interval = 1), 0.0:1.0:19.0)) ≈ 1.0 atol = 1.0e-10
end
