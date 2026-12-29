@testitem "Public censoring accessors" begin
    using ConvolvedDistributions: AbstractSolverMethod, NumericSolver
    using Distributions

    ic = interval_censored(Normal(5, 2), 0.5)
    @test CensoredDistributions.is_regular_intervals(ic)
    @test CensoredDistributions.interval_width(ic) == 0.5

    bounds = [0, 18, 65, 100]
    ic_arb = interval_censored(Gamma(4, 10), bounds)
    @test !CensoredDistributions.is_regular_intervals(ic_arb)
    @test support(ic_arb) == bounds
    @test support(truncated(ic_arb; lower = 10, upper = 70)) == [18, 65]

    pe = Uniform(0, 1)
    pc = primary_censored(LogNormal(1.5, 0.75), pe)
    @test CensoredDistributions.get_primary_event(pc) === pe
    @test CensoredDistributions.solver_method(pc) isa
        AbstractSolverMethod
    pc_num = primary_censored(
        LogNormal(1.5, 0.75), pe; method = NumericSolver()
    )
    @test CensoredDistributions.solver_method(pc_num) isa NumericSolver

    for f in (
            :interval_width, :is_regular_intervals,
            :get_primary_event, :solver_method,
        )
        @test Base.ispublic(CensoredDistributions, f)
    end
end

@testitem "Every law reports the number type of what it holds" begin
    using CensoredDistributions: CensoringIndicator, PrimaryEvent, _conditional
    using Distributions

    a, one = big"1.5", big"1.0"
    # `BigFloat` in one place and `Float64` or an integer everywhere else.
    delay, big_delay = LogNormal(1.5, 0.5), LogNormal(a, one)
    window, big_window = Uniform(0, 1), Uniform(0, one)
    primary = primary_censored(big_delay, window)
    plain = primary_censored(delay, window)
    laws = (
        primary, primary_censored(delay, big_window),
        ExponentiallyTilted(0.0, 1.0, a),
        primary_censored(delay, ExponentiallyTilted(0.0, 1.0, a)),
        primary_censored(truncated(big_delay; upper = 9.0), window),
        # The components' types are not in the type of either mixture.
        primary_censored(MixtureModel([big_delay, delay]), window),
        primary_censored(MixtureModel([Gamma(), big_delay]), window),
        interval_censored(primary, 1), interval_censored(plain, one),
        interval_censored(plain, [0, one, 9]),
        truncated(plain; upper = 9one),
        double_interval_censored(delay, big_window; upper = 9, interval = 1),
        latent(interval_censored(primary, 1)), CensoringIndicator(primary),
        PrimaryEvent(primary_censored(delay, big_window)),
        PrimaryConditional(plain, a), PrimaryConditional(primary, 0.5),
        PrimaryConditional(interval_censored(plain, 1), [a, a]),
        PrimaryConditional([plain, primary], [0.1, 0.2]),
        # The law of one observation given its primary event.
        _conditional(primary, 0.5), _conditional(plain, a),
        _conditional(interval_censored(primary, 1), 0.5),
        _conditional(interval_censored(plain, 1), a),
    )
    for law in laws
        @test Distributions.partype(law) == BigFloat
    end
    for law in (plain, interval_censored(plain, 1), latent(plain))
        @test @inferred(Distributions.partype(law)) == Float64
    end
    small = primary_censored(Gamma(2.0f0, 1.0f0), Uniform(0.0f0, 1.0f0))
    @test Distributions.partype(small) == Float32
end

@testitem "support lists the values a law can record" setup = [
    CensoringSetup,
] begin
    for (width, upper) in ((1, 10), (2, 14), (7, 14), (0.5, 5), (0.1, 2.05))
        d = double_interval_censored(DELAY, DAY; upper, interval = width)
        @test support(d) ≈ 0:width:upper
        @test sum(pdf(d, support(d))) ≈ 1
        cut = truncated(d; lower = 0.7, upper = 1.9)
        width > 1.9 && continue
        @test all(0.7 .<= support(cut) .<= 1.9)
        @test sum(pdf.(cut, support(cut))) ≈ 1
    end
    @test support(daily(; upper = 10)) === 0:1:10
    @test_throws "cannot be listed" support(daily())
end
