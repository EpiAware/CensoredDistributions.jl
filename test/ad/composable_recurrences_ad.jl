@testitem "ComposableRecurrences delay_masses ForwardDiff gradients" tags=[
    :ad, :forwarddiff] begin
    using CensoredDistributions
    using ComposableRecurrences: Convolution, Recurrence, delay_masses
    using DifferentiationInterface: AutoFiniteDifferences, AutoForwardDiff, gradient
    using Distributions: Gamma, LogNormal
    using FiniteDifferences: central_fdm

    fd = AutoFiniteDifferences(; fdm = central_fdm(5, 1))
    ad = AutoForwardDiff()
    series = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0]

    for (name,
        build_dist,
        θ) in [
        ("LogNormal",
            p -> double_interval_censored(LogNormal(p[1], p[2]);
                upper = 10.0, interval = 1),
            [1.5, 0.75]),
        ("Gamma",
            p -> double_interval_censored(Gamma(p[1], p[2]);
                upper = 15.0, interval = 1),
            [2.0, 1.5]),
        ("Gamma bare interval_censored",
            p -> interval_censored(Gamma(p[1], p[2]), 1.0), [2.0, 1.5])
    ]
        f_masses = p -> sum(delay_masses(build_dist(p), 8))
        @test gradient(f_masses, ad, θ) ≈ gradient(f_masses, fd, θ) rtol = 1e-6

        f_conv = p -> sum(Convolution(build_dist(p); lags = 8)(series))
        @test gradient(f_conv, ad, θ) ≈ gradient(f_conv, fd, θ) rtol = 1e-6

        f_rec = p -> sum(Recurrence(build_dist(p); lags = 8)(series))
        @test gradient(f_rec, ad, θ) ≈ gradient(f_rec, fd, θ) rtol = 1e-6
    end
end
