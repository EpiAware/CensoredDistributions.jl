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
    using ConvolvedDistributions: ExponentiallyTilted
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
    # The last interval starts below the upper bound.
    cases = ((1, 10, 9), (2, 14, 12), (7, 14, 7), (0.5, 5, 4.5), (0.1, 2.05, 2))
    for (width, upper, last_start) in cases
        d = double_interval_censored(DELAY, DAY; upper, interval = width)
        @test support(d) ≈ 0:width:last_start
        @test all(>(0), pdf(d, support(d)))
        @test sum(pdf(d, support(d))) ≈ 1
    end
    @test support(daily(; upper = 10)) === 0:1:9
    @test support(truncated(daily(); lower = 0.7, upper = 3.5)) == 1:3
    @test_throws "cannot be listed" support(daily())
end

@testitem "bounds on, between and outside the values a law records" setup = [
    CensoringSetup,
] begin
    using CensoredDistributions.EpiAwareADTools: truncated_ad_safe

    in_steps(interval) =
        double_interval_censored(DELAY, DAY; upper = 28, interval)
    laws = (
        in_steps(1), in_steps(2), in_steps(7), in_steps(0.5), in_steps(0.1),
        daily(),
        interval_censored(primary_censored(DELAY, DAY), [0, 1, 5, 9]),
        interval_censored(primary_censored(Normal(1, 2), DAY), 2),
    )
    bounds = (
        # On recorded values, between them, and outside them.
        (0, nothing), (7, nothing), (0.7, nothing), (-30.5, nothing),
        (nothing, 7), (nothing, 8.5), (nothing, 900.5),
        (0, 7), (7, 7), (0.7, 7), (0.3, 6), (1, 5.5), (0.7, 8.5), (-30, 900),
    )
    for d in laws, (lower, upper) in bounds,
            cut in (truncated, truncated_ad_safe)

        l, u = something(lower, -30), something(upper, 2000)
        every = d.boundaries isa Real ? (-28:d.boundaries:2000) : d.boundaries
        ys = [y for y in every if l - 1.0e-9 <= y <= u + 1.0e-9]
        isempty(ys) && continue
        law = cut(d; lower, upper)
        chances = pdf.(d, ys) ./ sum(pdf.(d, ys))
        below = cumsum(chances)
        @test pdf.(law, ys) ≈ chances rtol = 1.0e-6
        @test exp.(logpdf.(law, ys)) ≈ chances rtol = 1.0e-6
        @test cdf.(law, ys) ≈ below rtol = 1.0e-6
        @test cdf(law, first(ys) - 0.01) < 1.0e-12
        for p in (0.05, 0.5, 0.95)
            i = findfirst(>=(p), below)
            abs(below[i] - p) > 1.0e-6 && @test quantile(law, p) ≈ ys[i]
        end
        draws = rand(Xoshiro(1), law, 2_000)
        @test all(x -> any(≈(x; atol = 1.0e-9), ys), unique(draws))
        middle, spread = sum(ys .* chances), sum(ys .^ 2 .* chances)
        @test mean(draws) ≈ middle atol = 0.2 * sqrt(spread) + 1.0e-9
    end

    # A range that holds no value keeps nothing, not the interval around it.
    uneven = interval_censored(primary_censored(DELAY, DAY), [0, 1, 5, 9])
    for cut in (truncated, truncated_ad_safe)
        for (d, l, u) in (
                (daily(), 0.2, 0.7), (daily(), 3.1, 3.9), (in_steps(7), 1, 6),
                (uneven, 0.2, 0.7), (uneven, 1.2, 4.7),
            )
            @test_throws "records no value from $l to $u" cut(d, l, u)
        end
        for u in (nothing, 15)
            @test_throws "records no value at or above 12" cut(uneven, 12, u)
        end
        @test_throws "must not be above" cut(daily(), 3.0, 2.0)
        # A bound within rounding of a recorded value holds it.
        @test pdf(cut(in_steps(0.1), 0.25, 0.3), 0.3) ≈ 1
    end
end

@testitem "a law is censored at a value it records" setup = [
    CensoringSetup,
] begin
    # What is recorded at the bound or later sits on it.
    for (interval, u) in ((1, 5), (2, 6), (7, 7))
        d = double_interval_censored(DELAY, DAY; upper = 28, interval)
        law = censored(d; upper = u)
        @test pdf(law, u) ≈ sum(pdf(d, u:interval:28))
        @test sum(pdf.(law, 0:interval:u)) ≈ 1
        @test sum(exp.(logpdf.(law, 0:interval:u))) ≈ 1
    end
    d = daily(; upper = 20)
    @test pdf(censored(d; lower = 1.5), 1.5) ≈ cdf(d, 1)
    @test censored(d; lower = 1, upper = Inf) isa Distributions.Censored
    for bounds in ((; upper = 5.5), (; lower = 1, upper = 5.5))
        @test_throws "Use 5.0 or 6.0 in place of 5.5" censored(d; bounds...)
    end
    ages = interval_censored(DELAY, [0, 5, 9])
    @test_throws "Use 9.0 in place of 12" censored(ages; upper = 12)
    @test_throws "Use 0 in place of -1" censored(ages; upper = -1)
end
