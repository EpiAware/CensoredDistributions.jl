# Enzyme forward can take a float passed by keyword as its own derivative, when
# it is a global variable that is not `const` and the call is not inlined.
@testitem "Enzyme forward with bounds from global variables" tags = [
    :ad, :enzyme, :enzyme_forward,
] begin
    using ADTypes: AutoEnzyme
    using CensoredDistributions, Distributions
    using DifferentiationInterface: gradient
    using Enzyme: Enzyme, Const, Duplicated, autodiff
    using ForwardDiff: ForwardDiff

    # Globals of the test's module, with no `const`.
    lower, upper, width, days = 1.0, 10.0, 1.0, [2.0, 3.0, 5.0]
    delay(p) = LogNormal(p[1], p[2])
    one_day(p) = logpdf(
        double_interval_censored(
            delay(p), Uniform(0.0, 1.0); upper = upper, interval = width
        ), 3.0
    )
    all_days(p) = sum(
        logpdf(
            double_interval_censored(
                delay(p), Uniform(0.0, 1.0); lower = lower, upper = upper,
                interval = width
            ), days
        )
    )
    p = [1.2, 0.6]
    forward = Enzyme.set_runtime_activity(Enzyme.Forward)
    for f in (one_day, all_days), mode in (Enzyme.Forward, forward)
        exact = ForwardDiff.gradient(f, p)
        direct = map(([1.0, 0.0], [0.0, 1.0])) do dp
            only(autodiff(mode, Const(f), Duplicated(p, dp)))
        end
        @test collect(direct) ≈ exact
        @test gradient(f, AutoEnzyme(; mode), p) ≈ exact
    end
end
