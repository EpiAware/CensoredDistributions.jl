@testsnippet DuckADHelpers begin
    using CensoredDistributions
    using CensoredDistributions.ConvolvedDistributions: NumericSolver
    using Distributions
    using Random

    struct DuckADExp{T <: Real}
        rate::T
    end

    function Distributions.cdf(d::DuckADExp, x::Real)
        T = float(promote_type(typeof(x), typeof(d.rate)))
        return x <= 0 ? zero(T) : -expm1(-d.rate * x)
    end
    function Distributions.logcdf(d::DuckADExp, x::Real)
        T = float(promote_type(typeof(x), typeof(d.rate)))
        return x <= 0 ? -T(Inf) : log(-expm1(-d.rate * x))
    end
    function Distributions.ccdf(d::DuckADExp, x::Real)
        T = float(promote_type(typeof(x), typeof(d.rate)))
        return x <= 0 ? one(T) : exp(-d.rate * x)
    end
    function Distributions.logccdf(d::DuckADExp, x::Real)
        T = float(promote_type(typeof(x), typeof(d.rate)))
        return x <= 0 ? zero(T) : -d.rate * x
    end
    function Distributions.pdf(d::DuckADExp, x::Real)
        T = float(promote_type(typeof(x), typeof(d.rate)))
        return x < 0 ? zero(T) : d.rate * exp(-d.rate * x)
    end
    function Distributions.logpdf(d::DuckADExp, x::Real)
        T = float(promote_type(typeof(x), typeof(d.rate)))
        return x < 0 ? -T(Inf) : log(d.rate) - d.rate * x
    end
    Base.minimum(::DuckADExp) = 0.0
    Base.maximum(::DuckADExp) = Inf
    Base.rand(rng::AbstractRNG, d::DuckADExp) = randexp(rng) / d.rate
end

@testitem "ForwardDiff gradients with duck-typed distributions" tags = [
    :ad, :forwarddiff,
] setup = [DuckADHelpers] begin
    using ForwardDiff

    # PrimaryCensored AD parity against Distributions.Exponential
    g_pc_cdf_duck = ForwardDiff.gradient(
        θ -> cdf(primary_censored(DuckADExp(θ[1]), Uniform(0.0, 1.0)), 1.5),
        [0.4]
    )
    g_pc_cdf_ref = ForwardDiff.gradient(
        θ -> cdf(
            primary_censored(
                Exponential(inv(θ[1])), Uniform(0.0, 1.0);
                method = NumericSolver()
            ),
            1.5
        ),
        [0.4]
    )
    @test g_pc_cdf_duck ≈ g_pc_cdf_ref rtol = 1.0e-12

    g_pc_duck = ForwardDiff.gradient(
        θ -> logpdf(primary_censored(DuckADExp(θ[1]), Uniform(0.0, 1.0)), 1.5),
        [0.4]
    )
    g_pc_ref = ForwardDiff.gradient(
        θ -> logpdf(
            primary_censored(
                Exponential(inv(θ[1])), Uniform(0.0, 1.0);
                method = NumericSolver()
            ),
            1.5
        ),
        [0.4]
    )
    @test g_pc_duck ≈ g_pc_ref rtol = 1.0e-6

    # IntervalCensored vector logpdf AD parity (includes lower == minimum(d) =
    # 0.0 boundary)
    xs = [0.0, 1.0, 2.0, 3.0]
    g_ic_duck = ForwardDiff.gradient(
        θ -> sum(logpdf(interval_censored(DuckADExp(θ[1]), 1.0), xs)),
        [0.4]
    )
    g_ic_ref = ForwardDiff.gradient(
        θ -> sum(logpdf(interval_censored(Exponential(inv(θ[1])), 1.0), xs)),
        [0.4]
    )
    @test g_ic_duck ≈ g_ic_ref rtol = 1.0e-8

    # Boundary-only IntervalCensored query (lower <= minimum(d)) preserves Dual
    # sensitivity
    @test ForwardDiff.gradient(
        θ -> logpdf(interval_censored(DuckADExp(θ[1]), 1.0), 0.0),
        [0.4]
    ) ≈ ForwardDiff.gradient(
        θ -> logpdf(interval_censored(Exponential(inv(θ[1])), 1.0), 0.0),
        [0.4]
    ) rtol = 1.0e-8

    # DoubleIntervalCensored AD parity
    g_dic_duck = ForwardDiff.gradient(
        θ -> sum(
            logpdf(
                double_interval_censored(
                    DuckADExp(θ[1]), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 8.0
                ),
                xs
            )
        ),
        [0.4]
    )
    g_dic_ref = ForwardDiff.gradient(
        θ -> sum(
            logpdf(
                double_interval_censored(
                    Exponential(inv(θ[1])), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 8.0,
                    method = NumericSolver()
                ),
                xs
            )
        ),
        [0.4]
    )
    @test g_dic_duck ≈ g_dic_ref rtol = 1.0e-8

    # Float32 duck leaf gradient parity
    g_f32 = ForwardDiff.gradient(
        θ -> sum(
            logpdf(
                interval_censored(DuckADExp(θ[1]), 1.0f0),
                Float32[0.0, 1.0, 2.0]
            )
        ),
        Float32[0.4]
    )
    g_f32_ref = ForwardDiff.gradient(
        θ -> sum(
            logpdf(
                interval_censored(Exponential(inv(θ[1])), 1.0f0), Float32[
                    0.0, 1.0, 2.0,
                ]
            )
        ),
        Float32[0.4]
    )
    @test g_f32 ≈ g_f32_ref rtol = 1.0e-6
end

@testitem "Mooncake gradients with duck-typed distributions" tags = [
    :ad, :mooncake, :mooncake_reverse, :mooncake_forward,
] setup = [DuckADHelpers] begin
    using DifferentiationInterface: gradient, AutoForwardDiff, AutoMooncake,
        AutoMooncakeForward
    using ForwardDiff: ForwardDiff
    using Mooncake: Mooncake

    xs = [0.0, 1.0, 2.0, 3.0]
    targets = (
        θ -> sum(logpdf(interval_censored(DuckADExp(θ[1]), 1.0), xs)),
        θ -> cdf(primary_censored(DuckADExp(θ[1]), Uniform(0.0, 1.0)), 1.5),
        θ -> sum(
            logpdf(
                double_interval_censored(
                    DuckADExp(θ[1]), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 8.0
                ),
                xs
            )
        ),
    )
    for f in targets
        ref = gradient(f, AutoForwardDiff(), [0.4])
        @test gradient(f, AutoMooncake(), [0.4]) ≈ ref rtol = 1.0e-8
        @test gradient(f, AutoMooncakeForward(), [0.4]) ≈ ref rtol = 1.0e-8
    end
end

@testitem "Enzyme gradients with duck-typed distributions" tags = [
    :ad, :enzyme, :enzyme_reverse, :enzyme_forward,
] setup = [DuckADHelpers] begin
    using DifferentiationInterface: gradient, AutoForwardDiff, AutoEnzyme
    using Enzyme: Enzyme
    using ForwardDiff: ForwardDiff

    xs = [0.0, 1.0, 2.0, 3.0]
    targets = (
        θ -> sum(logpdf(interval_censored(DuckADExp(θ[1]), 1.0), xs)),
        θ -> cdf(primary_censored(DuckADExp(θ[1]), Uniform(0.0, 1.0)), 1.5),
        θ -> sum(
            logpdf(
                double_interval_censored(
                    DuckADExp(θ[1]), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 8.0
                ),
                xs
            )
        ),
    )
    for f in targets
        ref = gradient(f, AutoForwardDiff(), [0.4])
        @test gradient(
            f,
            AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse)),
            [0.4]
        ) ≈ ref rtol = 1.0e-8
        @test gradient(
            f,
            AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward)),
            [0.4]
        ) ≈ ref rtol = 1.0e-8
    end
end
