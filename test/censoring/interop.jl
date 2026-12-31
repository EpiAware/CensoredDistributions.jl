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
    @test sum(pdf.(dic, 0.0:1.0:14.0)) ≈ 1.0 atol = 1.0e-8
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
        @test cdf(pc_def, x) ≈ exact atol = 1.0e-6
    end
    @test sum(
        pdf.(
            double_interval_censored(
                od_def, Uniform(0, 1); interval = 1
            ), 0.0:1.0:400.0
        )
    ) ≈ occ atol = 1.0e-6
    @test sum(
        pdf.(
            double_interval_censored(
                od_def, Uniform(0, 1); upper = 20, interval = 1
            ), 0.0:1.0:19.0
        )
    ) ≈ 1.0 atol = 1.0e-10
end

@testitem "logmass is the log mass a censored law puts on a window" setup = [
    InteropHelpers,
] begin
    using ConvolvedDistributions: logmass
    d = primary_censored(Gamma(2.0, 1.5), Uniform(0.0, 1.0))
    for (l, u) in ((0.0, 1.0), (1.0, 3.0), (2.5, 7.0), (5.0, 20.0))
        @test logmass(d, l, u) ≈ log(cdf(d, u) - cdf(d, l))
    end
    # Empty and reversed windows carry no mass.
    @test logmass(d, 3.0, 3.0) == -Inf
    @test logmass(d, 4.0, 2.0) == -Inf
    # An open upper end is the survival function for a proper delay.
    @test logmass(d, 2.0, Inf) ≈ logccdf(d, 2.0)
    @test logmass(d, -Inf, Inf) ≈ 0.0 atol = 1.0e-12
    # Far in the upper tail the cdf difference rounds to zero; the survival
    # difference keeps it.
    @test isfinite(logmass(d, 60.0, 61.0))
    tail_mass = ccdf(d, 60.0) - ccdf(d, 61.0)
    @test logmass(d, 60.0, 61.0) ≈ log(tail_mass) rtol = 1.0e-6

    # A defective delay: an open upper end is the occurrence probability less
    # the cdf, not the survival function (which counts never-occurring mass).
    g = primary_censored(gate(Weibull(1.5, 2.0), 1.0, 3.0), Uniform(0.0, 1.0))
    occ = occurrence_probability(g)
    @test logmass(g, 2.0, Inf) ≈ log(occ - cdf(g, 2.0))
    @test logmass(g, 2.0, Inf) < logccdf(g, 2.0)
    @test logmass(g, -Inf, Inf) ≈ log(occ)
    @test logmass(g, 1.0, 3.0) ≈ log(cdf(g, 3.0) - cdf(g, 1.0))
end

@testitem "primary_event_on re-supports a primary event on a window" setup = [
    InteropHelpers,
] begin
    using ConvolvedDistributions: ExponentiallyTilted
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

@testitem "a delay that may not occur keeps its occurrence and gaps" setup = [
    CensoringSetup, InteropHelpers,
] begin
    for law in (gate(Weibull(1.5, 2.0), 1.0, 3.0), gate(Gamma(2, 1), 0.0, 3.0))
        occ = occurrence_probability(law)
        @test 0.1 < occ < 0.9
        b = [0.0, 1.0, 2.0, 4.0]
        for d in (
                primary_censored(law, DAY), interval_censored(law, 1.0),
                interval_censored(law, b), daily(law),
            )
            @test occurrence_probability(d) ≈ occ
            @test cdf(d, 100.0) ≈ occ atol = 1.0e-6
            draws = rand(Xoshiro(1), d, 20_000)
            @test eltype(draws) == Union{Missing, Float64}
            @test all(x -> ismissing(x) || insupport(d, x), draws)
            @test mean(ismissing, draws) ≈ 1 - occ atol = 0.015
            @test any(ismissing, [rand(Xoshiro(k), d) for k in 1:50])
        end
        # Truncation keeps only delays that occur.
        d = daily(law; upper = 10)
        @test occurrence_probability(d) == 1
        @test all(x -> 0 <= x < 10, rand(Xoshiro(2), d, 1000))
    end
    # A delay that always occurs has no missing draws.
    for d in (interval_censored(BASE, 1.0), primary_censored(BASE, DAY))
        @test occurrence_probability(d) == 1
        @test rand(Xoshiro(3), d, 5) isa Vector{Float64}
    end
end

@testitem "an interval-censored law is discrete over its intervals" setup = [
    CensoringSetup, InteropHelpers,
] begin
    ic = interval_censored(Gamma(2.0, 1.0), 1.0)
    @test Distributions.value_support(typeof(ic)) === Discrete
    @test cdf.(ic, 0:20) ≈ cumsum(pdf.(ic, 0:20))
    # A discrete law has no change-of-variables term, and truncation sums over
    # its atoms.
    @test logpdf(affine(ic; shift = 0.0, scale = 1.0), 3.0) ≈ logpdf(ic, 3.0)
    @test sum(pdf.(truncated(ic; upper = 4.0), 0:4)) ≈ 1
    @test sum(pdf.(truncated(ic; lower = 2.0), 0:80)) ≈ 1

    # With boundaries, the upper tail is on the last.
    b = [0.0, 2.0, 5.0, 8.0]
    d = interval_censored(Gamma(2.0, 2.0), b)
    @test pdf(d, b) ≈ diff([0; cdf.(Gamma(2.0, 2.0), [2.0, 5.0, 8.0]); 1])
    @test cdf.(d, b) ≈ cumsum(pdf.(d, b))
end

@testitem "a delay after a censored mixture finds its narrow parts" begin
    using ConvolvedDistributions: convolved
    using Distributions

    window, later = Uniform(0, 1), Gamma(2.0, 1.0)
    parts, weights = [Normal(3.0, 0.01), Normal(9.0, 0.01)], [0.4, 0.6]
    total = convolved(
        primary_censored(MixtureModel(parts, weights), window), later
    )
    for t in (4.0, 6.0, 9.5, 12.0)
        exact = sum(zip(weights, parts)) do (weight, part)
            weight * cdf(convolved(primary_censored(part, window), later), t)
        end
        @test cdf(total, t) ≈ exact rtol = 1.0e-8
    end
end

@testitem "a delay after a censored one keeps its accuracy" begin
    using ConvolvedDistributions: ExponentiallyTilted, convolved, density_breaks
    using Distributions
    using QuadGK: quadgk

    # The density of a primary-censored delay has a corner at the end of the
    # window, inside the range that the sum with a second delay runs over.
    second = LogNormal(0.8, 0.5)
    events = (Uniform(0, 1), ExponentiallyTilted(0.0, 1.0, 1.5))
    for delay in (Gamma(2.0, 1.5), Exponential(2.0), Uniform(1, 3)),
            event in events

        first_ = primary_censored(delay, event)
        breaks = sort(unique(density_breaks(first_)))
        @test minimum(delay) + maximum(event) in breaks
        total = convolved(first_, second)
        for x in (1.5, 5.0, 9.0)
            ends = [0.0; filter(b -> 0 < b < x, breaks); x]
            exact, _ = quadgk(ends...; rtol = 1.0e-10) do t
                return pdf(first_, t) * pdf(second, x - t)
            end
            @test logpdf(total, x) ≈ log(exact) atol = 1.0e-7
        end
    end
end

@testitem "daily scores under a changing hazard have a known type" begin
    # In a fresh process, because an earlier call can hide a type that is lost.
    script = """
    using CensoredDistributions, Distributions, ModifiedDistributions
    using ModifiedDistributions: LogLink
    hazards = fill(0.01, 55)
    effect = piecewise_effect(; breaks = 1.0:54.0, multipliers = hazards)
    law = modify(Exponential(1.0), effect; link = LogLink)
    d = interval_censored(law, 1)
    print(Base.infer_return_type(logpdf, (typeof(d), Int)), " ")
    print(Base.infer_return_type(logpdf, (typeof(d), UnitRange{Int})))
    """
    julia = `$(Base.julia_cmd()) --project=$(Base.active_project())`
    @test readchomp(`$julia -e $script`) == "Float64 Vector{Float64}"
end

@testitem "a fixed delay moves the primary event" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: ExponentiallyTilted

    for a in (2, 2.5), window in (DAY, ExponentiallyTilted(0.0, 1.0, 0.8))
        d = primary_censored(Dirac(a), window)
        for x in (a - 0.1, a + 0.4, a + 1.1)
            @test pdf(d, x) ≈ pdf(window, x - a)
            @test cdf(d, x) ≈ cdf(window, x - a) atol = 1.0e-14
        end
        @test mean(d) ≈ a + mean(window)
        @test quantile(d, 0.3) ≈ a + quantile(window, 0.3)

        # The part of the window that puts the event on each day.
        chances(a) = [cdf(window, n + 1 - a) - cdf(window, n - a) for n in 0:4]
        for law in (daily(Dirac(a), window), daily(Dirac(a), window; upper = 6))
            @test pdf(law, 0:4) ≈ chances(a) atol = 1.0e-14
            @test pdf.(law, 0:4) ≈ chances(a) atol = 1.0e-14
        end
        mix = daily(MixtureModel([Dirac(a), Dirac(a + 1)], [0.3, 0.7]), window)
        both = 0.3 .* chances(a) .+ 0.7 .* chances(a + 1)
        @test pdf(mix, 0:4) ≈ both atol = 1.0e-14
    end
end

@testitem "a law held by other parameters is scored as the family" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: ConvolvedDistributions, NumericSolver

    struct GammaByMean{T} <: ContinuousUnivariateDistribution
        mean::T
    end
    Distributions.params(d::GammaByMean) = (d.mean,)
    Distributions.minimum(::GammaByMean) = 0.0
    Distributions.maximum(::GammaByMean) = Inf
    family(d::GammaByMean) = Gamma(2.0, d.mean / 2)
    for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf)
        @eval Distributions.$f(d::GammaByMean, x::Real) = $f(family(d), x)
    end
    Distributions.quantile(d::GammaByMean, p::Real) = quantile(family(d), p)
    ConvolvedDistributions.has_native_law(d::GammaByMean) = d.mean > 0
    ConvolvedDistributions.native_law(d::GammaByMean) = family(d)

    held, native = GammaByMean(3.0), Gamma(2.0, 1.5)
    other = LogNormal(1.0, 0.5)
    mix(d) = MixtureModel([d, other], [0.4, 0.6])
    days = 0.0:14.0
    for form in (identity, mix, d -> truncated(d; upper = 12.0))
        for bounds in ((;), (; upper = 15.0), (; lower = 1.0, upper = 15.0))
            law = daily(form(held); bounds...)
            exact = daily(form(native); bounds...)
            # The closed form gives the same numbers, and an integral would not.
            @test logpdf(law, days) == logpdf(exact, days)
            @test logpdf.(law, days) ≈ logpdf.(exact, days) rtol = 1.0e-13
        end
        law = primary_censored(form(held), DAY)
        exact = primary_censored(form(native), DAY)
        @test logpdf(law, 3.7) == logpdf(exact, 3.7)
        @test cdf(law, 3.7) == cdf(exact, 3.7)
    end
    integral = primary_censored(native, DAY; method = NumericSolver())
    @test cdf(integral, 3.7) != cdf(primary_censored(native, DAY), 3.7)

    # It is stored as it was given.
    @test get_dist(primary_censored(held, DAY)) === held
end

@testitem "a delay of your own scores by its closed form" setup = [
    CensoringSetup,
] begin
    using ConvolvedDistributions: ConvolvedDistributions as CD,
        ExponentiallyTilted, convolved
    using QuadGK

    struct Lomax{T <: Real} <: ContinuousUnivariateDistribution
        shape::T
        scale::T
    end
    Distributions.partype(::Lomax{T}) where {T} = T
    Distributions.params(d::Lomax) = (d.shape, d.scale)
    Distributions.minimum(d::Lomax) = zero(d.scale)
    Distributions.maximum(d::Lomax) = oftype(d.scale, Inf)
    function Distributions.logpdf(d::Lomax, x::Real)
        x < 0 && return oftype(d.scale, -Inf)
        return log(d.shape / d.scale) - (d.shape + 1) * log1p(x / d.scale)
    end
    Distributions.pdf(d::Lomax, x::Real) = exp(logpdf(d, x))
    Distributions.logccdf(d::Lomax, x::Real) =
        -d.shape * log1p(max(x, 0) / d.scale)
    Distributions.ccdf(d::Lomax, x::Real) = exp(logccdf(d, x))
    Distributions.cdf(d::Lomax, x::Real) = -expm1(logccdf(d, x))
    Distributions.logcdf(d::Lomax, x::Real) = log(cdf(d, x))
    Distributions.quantile(d::Lomax, p::Real) =
        d.scale * expm1(-log1p(-p) / d.shape)

    delay = Lomax(3.0, 6.0)
    tilted = ExponentiallyTilted(0.0, 1.0, 0.3)
    score(θ) = logpdf(daily(Lomax(θ[1], θ[2]); upper = 30.0), 3.0)
    by_integral = score([3.0, 6.0])
    below(t) = quadgk(u -> cdf(delay, t - u), 0, 1; rtol = 1.0e-12)[1]
    @test by_integral ≈ log((below(4.0) - below(3.0)) / below(30.0))

    function CD.upper_partial_expectation(d::Lomax)
        return function (t)
            s = max(t, 0)
            return (s + (d.scale + s) / (d.shape - 1)) * ccdf(d, s)
        end
    end
    function CD.partial_expectation(d::Lomax)
        above = CD.upper_partial_expectation(d)
        return t -> above(0) - above(t)
    end
    @test score([3.0, 6.0]) ≈ by_integral rtol = 1.0e-12

    # The default solver takes the same route as a plain sum.
    for (law, event) in (
            (delay, DAY), (delay, tilted), (LogNormal(1.2, 0.5), tilted),
        )
        for f in (cdf, logccdf, logpdf)
            @test f(primary_censored(law, event), 3.7) ==
                f(convolved(event, law), 3.7)
        end
    end
end
