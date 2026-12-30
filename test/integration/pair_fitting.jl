# Fits to pairs of dates with a cut-off, by maximum likelihood.
@testsnippet PairFitting begin
    using Distributions
    using Optim: Optim
    using Random: Xoshiro

    # The first event falls within a day, the delay is recorded in days, and
    # each pair is followed for its own number of days.
    function simulate_pairs(rng, delay, n)
        pairs = NamedTuple{(:delay, :upper), Tuple{Int, Int}}[]
        while length(pairs) < n
            upper = rand(rng, 5:15)
            days = floor(Int, rand(rng) + rand(rng, delay))
            days < upper && push!(pairs, (; delay = days, upper))
        end
        return pairs
    end

    # `start` holds the parameters of `law` the search begins from.
    function fit_pairs(
            law, pairs; uppers = [p.upper for p in pairs], start = [2.0, 2.0]
        )
        days = [p.delay for p in pairs]
        # One number for a cut-off of each pair, and one for each delay
        # without any.
        score(θ) = sum(
            logpdf(
                double_interval_censored(
                    law(exp.(θ)...), Uniform(0, 1);
                    upper = uppers, interval = 1
                ), days
            )
        )
        best = Optim.optimize(θ -> -score(θ), log.(start))
        return law(exp.(Optim.minimizer(best))...)
    end
end

@testitem "A fit with the cut-off of each pair recovers the mean" setup = [
    PairFitting,
] begin
    truth = Gamma(2.5, 2.0)
    pairs = simulate_pairs(Xoshiro(1), truth, 500)
    fit = fit_pairs(Gamma, pairs)
    @test mean(fit) ≈ mean(truth) rtol = 0.1

    # Leaving the cut-off out makes the delay look shorter.
    naive = fit_pairs(Gamma, pairs; uppers = nothing)
    @test mean(naive) < mean(fit) - 0.5
end

@testitem "A fit with the cut-off of each pair recovers the median" setup = [
    PairFitting,
] begin
    for truth in (LogNormal(1.5, 0.5), Weibull(2.0, 6.0))
        pairs = simulate_pairs(Xoshiro(2), truth, 500)
        fit = fit_pairs(typeof(truth).name.wrapper, pairs)
        @test median(fit) ≈ median(truth) rtol = 0.1
    end
end

@testitem "A fit of a sum of delays recovers the law of the sum" setup = [
    PairFitting,
] begin
    using ConvolvedDistributions: convolved

    # Different stages can give nearly the same sum, so only the sum is checked.
    truth = convolved(Gamma(2.0, 1.0), Exponential(2.0))
    law(shape, scale, wait) = convolved(Gamma(shape, scale), Exponential(wait))
    pairs = simulate_pairs(Xoshiro(4), truth, 500)
    fit = fit_pairs(law, pairs; start = [1.5, 1.5, 1.0])
    @test fit isa typeof(truth)
    @test mean(fit) ≈ mean(truth) rtol = 0.1
    @test median(fit) ≈ median(truth) rtol = 0.1
end
