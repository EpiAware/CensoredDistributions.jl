@testitem "Second derivatives of quantiles" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    using CensoredDistributions, Distributions

    window = Uniform(0.0, 1.0)
    capped(delay) = truncated(primary_censored(delay, window); upper = 8.0)
    single(scale) = Gamma(2.0, scale)
    mixed(scale) = MixtureModel(
        [Gamma(2.0, scale), LogNormal(1.0, 0.5)], [0.4, 0.6]
    )
    laws = (
        θ -> capped(single(θ)),
        θ -> primary_censored(mixed(θ), window),
        θ -> capped(mixed(θ)),
    )
    # Differences of the quantile itself, so no derivative checks another.
    function second_differences(f, x; h = 1.0e-3)
        at(i, j) = f(x .+ h .* (i, j))
        both = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / 4
        first = at(1, 0) - 2 * at(0, 0) + at(-1, 0)
        second = at(0, 1) - 2 * at(0, 0) + at(0, -1)
        return [first both; both second] ./ h^2
    end

    @testset "law $i" for (i, law) in enumerate(laws)
        f(x) = quantile(law(x[1]), x[2])
        x = [1.5, 0.4]
        @test ForwardDiff.hessian(f, x) ≈ second_differences(f, x) rtol = 1.0e-4
    end
end
