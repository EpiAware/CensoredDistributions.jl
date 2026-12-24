@testsnippet DuckCensoringHelpers begin
    using CensoredDistributions
    using Distributions
    using Random
    using ConvolvedDistributions: NumericSolver, GaussLegendre

    # Zero-type-parameter duck distribution with only the minimal 9 methods (no
    # UnivariateDistribution supertype, eltype, partype, insupport, or params).
    struct DuckFixedExp end

    function Distributions.cdf(::DuckFixedExp, x::Real)
        return x <= 0 ? zero(float(x)) : -expm1(-0.5 * x)
    end
    function Distributions.logcdf(::DuckFixedExp, x::Real)
        return x <= 0 ? -oftype(float(x), Inf) : log(-expm1(-0.5 * x))
    end
    function Distributions.ccdf(::DuckFixedExp, x::Real)
        return x <= 0 ? one(float(x)) : exp(-0.5 * x)
    end
    function Distributions.logccdf(::DuckFixedExp, x::Real)
        return x <= 0 ? zero(float(x)) : -0.5 * x
    end
    function Distributions.pdf(::DuckFixedExp, x::Real)
        return x < 0 ? zero(float(x)) : 0.5 * exp(-0.5 * x)
    end
    function Distributions.logpdf(::DuckFixedExp, x::Real)
        return x < 0 ? -oftype(float(x), Inf) : log(0.5) - 0.5 * x
    end
    Base.minimum(::DuckFixedExp) = 0.0
    Base.maximum(::DuckFixedExp) = Inf
    Base.rand(rng::AbstractRNG, ::DuckFixedExp) = randexp(rng) / 0.5

    # Duck-typed primary event distribution implementing only the minimal
    # contract.
    struct DuckUniform
        a::Float64
        b::Float64
    end

    function Distributions.cdf(d::DuckUniform, x::Real)
        T = float(promote_type(typeof(x), Float64))
        x <= d.a && return zero(T)
        x >= d.b && return one(T)
        return T((x - d.a) / (d.b - d.a))
    end
    Distributions.logcdf(d::DuckUniform, x::Real) = log(Distributions.cdf(d, x))
    Distributions.ccdf(d::DuckUniform, x::Real) = 1 - Distributions.cdf(d, x)
    Distributions.logccdf(d::DuckUniform, x::Real) = log(
        Distributions.ccdf(d, x)
    )
    function Distributions.pdf(d::DuckUniform, x::Real)
        T = float(promote_type(typeof(x), Float64))
        return d.a <= x <= d.b ? T(1 / (d.b - d.a)) : zero(T)
    end
    function Distributions.logpdf(d::DuckUniform, x::Real)
        T = float(promote_type(typeof(x), Float64))
        return d.a <= x <= d.b ? T(-log(d.b - d.a)) : -T(Inf)
    end
    Base.minimum(d::DuckUniform) = d.a
    Base.maximum(d::DuckUniform) = d.b
    Distributions.params(d::DuckUniform) = (d.a, d.b)
    Base.rand(rng::AbstractRNG, d::DuckUniform) = d.a + (d.b - d.a) * rand(rng)

    include(joinpath(@__DIR__, "..", "duck_exponential.jl"))
end

@testitem "Duck-typed PrimaryCensored parity and interface" setup = [
    DuckCensoringHelpers,
] begin
    ref = primary_censored(
        Exponential(2.0), Uniform(0.0, 1.0); method = NumericSolver()
    )
    cases = [
        primary_censored(DuckFixedExp(), Uniform(0.0, 1.0)),
        primary_censored(DuckFixedExp(), DuckUniform(0.0, 1.0)),
        primary_censored(Exponential(2.0), DuckUniform(0.0, 1.0)),
        primary_censored(DuckExponential(0.5), DuckUniform(0.0, 1.0)),
    ]

    for pc in cases
        @test pc isa UnivariateDistribution{Continuous}
        @test eltype(pc) === Float64
        @test minimum(pc) == minimum(ref)
        @test maximum(pc) == maximum(ref)
        @test insupport(pc, 0.5)
        @test !insupport(pc, -0.5)
        @test params(pc) == params(cases[end]) || params(pc) isa Tuple

        for x in (-0.5, 0.0, 0.5, 1.5, 4.0)
            @test cdf(pc, x) ≈ cdf(ref, x) atol = 1.0e-10
            @test ccdf(pc, x) ≈ ccdf(ref, x) atol = 1.0e-10
            @test pdf(pc, x) ≈ pdf(ref, x) atol = 1.0e-10
            if x > 0
                @test logcdf(pc, x) ≈ logcdf(ref, x) atol = 1.0e-10
                @test logpdf(pc, x) ≈ logpdf(ref, x) atol = 1.0e-10
            end
            @test logccdf(pc, x) ≈ logccdf(ref, x) atol = 1.0e-10
        end

        @test quantile(pc, 0.5) ≈ quantile(ref, 0.5) atol = 1.0e-6
        samps = rand(MersenneTwister(1), pc, 25)
        @test length(samps) == 25
        @test all(>=(0.0), samps)

        tpc = truncated(pc, 0.5, 4.0)
        tref = truncated(ref, 0.5, 4.0)
        @test cdf(tpc, 1.5) ≈ cdf(tref, 1.5) atol = 1.0e-10
    end
    @test params(cases[1]) == (0.0, 1.0)
    @test params(cases[2]) == (0.0, 1.0)
    @test params(cases[4]) == (0.5, 0.0, 1.0)
end

@testitem "Duck-typed IntervalCensored parity and interface" setup = [
    DuckCensoringHelpers,
] begin
    for boundaries in (1.0, [0.0, 1.0, 3.0, 7.0])
        ref = interval_censored(Exponential(2.0), boundaries)
        for duck in (DuckFixedExp(), DuckExponential(0.5))
            ic = interval_censored(duck, boundaries)
            @test ic isa UnivariateDistribution
            @test eltype(ic) === Float64
            @test minimum(ic) == minimum(ref)
            @test maximum(ic) == maximum(ref)
            @test insupport(ic, 1.0)
            @test !insupport(ic, -1.0)
            @test params(ic) == (
                duck isa DuckFixedExp ? (boundaries,) : (0.5, boundaries)
            )

            xs = boundaries isa Real ? [0.0, 1.0, 2.0, 5.0] : [0.0, 1.0, 3.0]
            @test pdf(ic, xs) ≈ pdf(ref, xs) atol = 1.0e-12
            @test logpdf(ic, xs) ≈ logpdf(ref, xs) atol = 1.0e-12

            for x in xs
                @test pdf(ic, x) ≈ pdf(ref, x) atol = 1.0e-12
                @test logpdf(ic, x) ≈ logpdf(ref, x) atol = 1.0e-12
                @test cdf(ic, x) ≈ cdf(ref, x) atol = 1.0e-12
                @test logcdf(ic, x) ≈ logcdf(ref, x) atol = 1.0e-12
                @test ccdf(ic, x) ≈ ccdf(ref, x) atol = 1.0e-12
                @test logccdf(ic, x) ≈ logccdf(ref, x) atol = 1.0e-12
            end

            @test quantile(ic, 0.4) == quantile(ref, 0.4)
            @test rand(MersenneTwister(2), ic, 10) isa Vector{Float64}
            @test cdf(truncated(ic, 0.0, 3.0), 1.0) ≈
                cdf(truncated(ref, 0.0, 3.0), 1.0) atol = 1.0e-12
        end
    end

    # Float32 duck leaf preserves Float32 parameter type without widening to
    # Float64
    ic_f32 = interval_censored(DuckExponential(0.5f0), 1.0f0)
    @test Distributions.partype(ic_f32) === Float32
end

@testitem "Duck-typed double_interval_censored parity, validation" setup = [
    DuckCensoringHelpers,
] begin
    ref = double_interval_censored(
        Exponential(2.0), Uniform(0.0, 1.0); interval = 1.0, upper = 8.0,
        method = NumericSolver()
    )
    dic = double_interval_censored(
        DuckFixedExp(), DuckUniform(0.0, 1.0); interval = 1.0, upper = 8.0
    )

    xs = 0.0:1.0:7.0
    @test pdf(dic, xs) ≈ pdf(ref, xs) atol = 1.0e-10
    @test logpdf(dic, xs) ≈ logpdf(ref, xs) atol = 1.0e-10
    @test cdf(dic, 2.0) ≈ cdf(ref, 2.0) atol = 1.0e-10

    # Primary-only pass-through when no interval/bounds are given
    dic_primary = double_interval_censored(
        DuckExponential(0.5), DuckUniform(0.0, 1.0)
    )
    @test dic_primary isa CensoredDistributions.PrimaryCensored

    # Reject Number and AbstractArray inputs cleanly
    for bad in (7, 1.5, [1.0, 2.0])
        @test_throws ArgumentError CensoredDistributions.PrimaryCensored(
            bad, Uniform(0, 1),
            NumericSolver(
                GaussLegendre()
            )
        )
        @test_throws ArgumentError CensoredDistributions.PrimaryCensored(
            DuckFixedExp(), bad,
            NumericSolver(
                GaussLegendre()
            )
        )
        @test_throws ArgumentError primary_censored(bad, Uniform(0, 1))
        @test_throws ArgumentError primary_censored(DuckFixedExp(), bad)
        @test_throws ArgumentError CensoredDistributions.IntervalCensored(
            bad, 1.0
        )
        @test_throws ArgumentError interval_censored(bad, 1.0)
        @test_throws ArgumentError interval_censored(bad, [0.0, 1.0, 2.0])
        @test_throws ArgumentError double_interval_censored(
            bad, Uniform(0, 1); interval = 1.0
        )
        @test_throws ArgumentError double_interval_censored(
            DuckFixedExp(), bad; interval = 1.0
        )
    end
end

@testitem "Duck-typed delay in the conditional and latent forms" setup = [
    DuckCensoringHelpers,
] begin
    # `DuckFixedExp` is an exponential law with mean 2.
    pe = Uniform(0, 1)
    laws(delay) = (
        primary_censored(delay, pe),
        double_interval_censored(delay, pe; upper = 10, interval = 1),
    )
    ps = [0.2, 0.5, 0.9]
    ys = [3.0, 4.0, 2.0]
    for (duck, ref) in zip(laws(DuckFixedExp()), laws(Exponential(2.0)))
        @test logpdf(PrimaryConditional(duck, 0.3), 2.0) ≈
            logpdf(PrimaryConditional(ref, 0.3), 2.0)
        @test insupport(PrimaryConditional(duck, 0.3), 2.0)
        @test logpdf(PrimaryConditional(duck, ps), ys) ≈
            logpdf(PrimaryConditional(ref, ps), ys)
        @test logpdf(latent(duck), [0.3, 2.0]) ≈ logpdf(latent(ref), [0.3, 2.0])
    end
    pc = PrimaryConditional(primary_censored(DuckFixedExp(), pe), 0.3)
    ref = PrimaryConditional(primary_censored(Exponential(2.0), pe), 0.3)
    for f in (cdf, logcdf, ccdf, logccdf)
        @test f(pc, 2.0) ≈ f(ref, 2.0)
    end
end

@testitem "A traced number is not unpacked or compared" begin
    using Distributions
    import CensoredDistributions as CD

    # Like the number of a tracing compiler: a `Number` that is not a `Real`,
    # with a field that has no fixed length, and that no branch can test.
    struct Traced{T} <: Number
        paths::Tuple
        x::T
    end
    traced(x) = Traced((), x)
    Base.float(::Type{Traced{T}}) where {T} = Traced{T}
    Base.promote_rule(::Type{Traced{T}}, ::Type{Float64}) where {T} = Traced{T}
    Base.zero(::Union{Traced{T}, Type{Traced{T}}}) where {T} = traced(zero(T))
    Base.one(::Union{Traced{T}, Type{Traced{T}}}) where {T} = traced(one(T))
    Base.:-(a::Traced, b::Traced) = traced(a.x - b.x)
    Base.:/(a::Traced, b::Traced) = traced(a.x / b.x)
    Base.clamp(a::Traced, lo::Traced, hi::Traced) =
        traced(clamp(a.x, lo.x, hi.x))

    struct TracedLaw{T} <: ContinuousUnivariateDistribution
        rate::T
    end
    Distributions.partype(::TracedLaw{T}) where {T} = T
    Distributions.minimum(::TracedLaw) = 0.0
    Distributions.maximum(::TracedLaw) = Inf

    law = TracedLaw(traced(1.0))
    @test_throws MethodError law.rate < law.rate
    primary = primary_censored(law, Uniform(0.0, 1.0))
    @test Distributions.partype(primary) == Traced{Float64}
    for d in (law, interval_censored(law, 1))
        share = CD._share_from_cdfs(d, 1.0, 2.0, traced(0.2), traced(0.5))
        @test share.x ≈ 0.3
    end

    # A truncation that keeps little still scores from log probabilities.
    far = truncated(
        primary_censored(Gamma(2.0, 1.0), Uniform(0, 1)); lower = 40
    )
    @test CD._keeps_little(far)
    @test sum(pdf(interval_censored(far, 1), 40:90)) ≈ 1
end
