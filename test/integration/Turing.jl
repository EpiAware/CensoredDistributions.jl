@testsnippet TuringModels begin
    using DynamicPPL, Turing
    using FlexiChains
    using FlexiChains: Prefixed  # MCMCChains exports this name too
    using ModifiedDistributions: weight

    @model function delay_model()
        mu ~ Normal(1.0, 2.0)
        sigma ~ truncated(Normal(0.5, 1); lower = 0.0)
        return LogNormal(mu, sigma)
    end

    # Records scored by `law(delay, i)`, with a weight each.
    @model function records_model(law, n)
        dist ~ to_submodel(delay_model())
        obs ~ product_distribution([weight(law(dist, i)) for i in 1:n])
    end

    const PRIMARY_WINDOWS = [2, 1, 3, 2, 1]
    const INTERVALS = [2, 1, 2, 3, 1]
    const FOLLOW_UPS = [10, 9, 11, 10, 12]
    const LAWS = (
        (delay, i) -> delay,
        (delay, i) -> truncated(
            interval_censored(delay, INTERVALS[i]); upper = FOLLOW_UPS[i]
        ),
        (delay, i) -> double_interval_censored(
            delay, Uniform(0, PRIMARY_WINDOWS[i]);
            upper = FOLLOW_UPS[i], interval = INTERVALS[i]
        ),
    )
    const VALUES = [2, 3, 4, 3, 5]
    conditioned(law, weights) = records_model(law, 5) |
        (obs = (values = VALUES, weights = weights),)
end

@testitem "a Turing model scores each record by its own law" tags = [
    :turing,
] setup = [CensoringSetup, TuringModels] begin
    weights = [2.0, 1.0, 0.5, 1.0, 3.0]
    at = Dict(@varname(dist.mu) => 1.2, @varname(dist.sigma) => 0.6)
    for law in LAWS
        by_hand = sum(1:5) do i
            return weights[i] * logpdf(law(LogNormal(1.2, 0.6), i), VALUES[i])
        end
        @test loglikelihood(conditioned(law, weights), at) ≈ by_hand
    end
end

@testitem "Turing samples and simulates from the censored models" tags = [
    :turing,
] setup = [CensoringSetup, TuringModels] begin
    for law in LAWS
        chain = sample(
            Xoshiro(1), conditioned(law, ones(5)), NUTS(), 100;
            chain_type = VNChain, progress = false
        )
        @test all(isfinite, chain[Prefixed(@varname(mu))])
        @test all(>(0), chain[Prefixed(@varname(sigma))])
    end

    draws = rand(Xoshiro(1), records_model(last(LAWS), 5))[@varname(obs)]
    @test all(0 .<= draws .< FOLLOW_UPS)
    @test all(iszero, draws .% INTERVALS)
end
