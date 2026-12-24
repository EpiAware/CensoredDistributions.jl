# Public-API tests for the interval-censored / truncated primary conditional
# (`src/censoring/secondary_conditional.jl`), reached through
# `PrimaryConditional` and the batched
# `logpdf(PrimaryConditional(latent(d), ps), ys)`.

@testitem "PrimaryConditional support on a regular-width pipeline" begin
    using Distributions

    delay = Gamma(2.0, 1.5)
    pe = Uniform(0.0, 1.0)

    # Truncated at an interval edge: the last bin [9, 10) is the top of support.
    d = double_interval_censored(delay, pe; upper = 10, interval = 1)
    pc = PrimaryConditional(d, 0.4)
    @test minimum(pc) == 0.0
    @test maximum(pc) == 9.0
    @test insupport(pc, 0.0)
    @test insupport(pc, 9.0)
    @test !insupport(pc, 10.0)
    @test !insupport(pc, -1.0)

    # Truncated inside a bin: the partial bin [9, 10) still overlaps [p, 9.5).
    d_mid = double_interval_censored(delay, pe; upper = 9.5, interval = 1)
    @test maximum(PrimaryConditional(d_mid, 0.4)) == 9.0

    # An unbounded delay with no truncation keeps infinite support ends.
    d_inf = interval_censored(primary_censored(Normal(3.0, 1.0), pe), 1)
    pc_inf = PrimaryConditional(d_inf, 0.4)
    @test minimum(pc_inf) == -Inf
    @test maximum(pc_inf) == Inf
end

@testitem "Latent records average to the marginal at every value" setup = [
    CensoringSetup,
] begin
    primary = primary_censored(DELAY, DAY)
    bounds = [2, 4, 8]
    laws = (
        # The end boundaries hold the mass outside them.
        (interval_censored(primary, bounds), bounds),
        (
            interval_censored(
                truncated(primary; lower = 1, upper = 20), bounds
            ),
            bounds,
        ),
        (daily(), (0, 3, 60, 400)),
        (daily(; lower = 2, upper = 9), 0:9),
    )
    for (d, ys) in laws, y in ys
        averaged = average_over(DAY; breaks = (0.5,)) do p
            return pdf(PrimaryConditional(d, p), y)
        end
        @test averaged ≈ pdf(d, y) rtol = 1.0e-7 atol = 1.0e-12
        ps = [0.1, 0.6]
        @test logpdf(PrimaryConditional(d, ps), [y, y]) ≈
            sum(logpdf(PrimaryConditional(d, p), y) for p in ps)
    end
end

@testitem "Latent draws past the boundaries are recorded on the end ones" setup = [
    CensoringSetup,
] begin
    bounds = [2, 4, 8]
    d = interval_censored(primary_censored(DELAY, DAY), bounds)
    pc = PrimaryConditional(d, 0.5)
    n = 20_000
    draws = rand(Xoshiro(1), pc, n)
    @test sort(unique(draws)) == bounds
    for b in bounds
        chance = pdf(pc, b)
        spread = sqrt(chance * (1 - chance) / n)
        @test count(==(b), draws) / n ≈ chance atol = 5 * spread
    end
end

@testitem "A latent record keeps its score when its mass underflows" setup = [
    CensoringSetup,
] begin
    d = daily(Gamma(2.0, 1.0))
    tail(x) = log1p(x) - x
    exact(y, p) = tail(y - p) + log1p(-exp(tail(y + 1 - p) - tail(y - p)))
    @test logpdf(PrimaryConditional(d, 0.5), 800) ≈ exact(800, 0.5)
    # Beside a record that does not underflow, and one that is impossible.
    ys = [800, 5]
    ps = [0.1, 0.6]
    @test logpdf(PrimaryConditional(d, ps), ys) ≈ sum(exact.(ys, ps))
    @test logpdf(PrimaryConditional(d, [0.1, 7.0]), ys) == -Inf
    bounded = daily(Gamma(2.0, 1.0); lower = 2, upper = 9)
    @test logpdf(PrimaryConditional(bounded, ps), [3, 9]) == -Inf
    # A delay whose kept mass underflows still has its log.
    law = Normal(1000, 1)
    kept = truncated(law; upper = 10)
    d = interval_censored(primary_censored(kept, DAY), 1)
    share(y, p) = logcdf(law, y + 1 - p) - logcdf(law, 10)
    @test logpdf(PrimaryConditional(d, 0.5), 6) ≈ share(6, 0.5)
    @test logpdf(PrimaryConditional(d, ps), [6, 7]) ≈ sum(share.([6, 7], ps))
end

@testitem "PrimaryConditional support on arbitrary interval boundaries" begin
    using Distributions

    pe = Uniform(0.0, 1.0)
    b = [0.0, 1.0, 2.5, 4.0, 7.0, 10.0]
    d = interval_censored(primary_censored(Gamma(2.0, 1.5), pe), b)

    pc = PrimaryConditional(d, 0.4)
    @test minimum(pc) == 0.0
    # The delay is unbounded, and the last boundary holds the mass above it.
    @test maximum(pc) == 10.0
    @test insupport(pc, 10.0)
    @test insupport(pc, 3.0)
    @test minimum(PrimaryConditional(d, 3.0)) == 2.5

    # A primary past the last boundary leaves only the final boundary.
    @test minimum(PrimaryConditional(d, 12.0)) == 10.0

    # A bounded delay that ends below the first boundary falls back to it.
    d_low = interval_censored(
        primary_censored(truncated(Gamma(2.0, 1.5); upper = 1.0), pe),
        [2.0, 3.0, 5.0]
    )
    @test maximum(PrimaryConditional(d_low, 0.0)) == 2.0
end

@testitem "PrimaryConditional on a truncated pipeline: shifted delay" begin
    using Distributions

    delay = Gamma(2.0, 1.5)
    pe = Uniform(0.0, 1.0)
    d = double_interval_censored(delay, pe; upper = 10)
    p = 0.4
    pc = PrimaryConditional(d, p)

    @test minimum(pc) == p
    @test maximum(pc) == 10.0
    @test insupport(pc, 3.0)
    @test !insupport(pc, 11.0)
    @test !insupport(pc, 0.2)

    # Inside the window: the delay density at the gap, scaled by the marginal
    # truncation constant Z = P(P + S <= 10).
    logZ = log(cdf(primary_censored(delay, pe), 10.0))
    @test logpdf(pc, 3.0) ≈ logpdf(delay, 3.0 - p) - logZ
    @test logpdf(pc, 11.0) == -Inf
    @test logpdf(pc, 0.2) == -Inf
end

@testitem "PrimaryConditional rand stays on the grid and in support" begin
    using Distributions
    using Random

    rng = Xoshiro(20261214)
    delay = Gamma(2.0, 1.5)
    pe = Uniform(0.0, 1.0)
    p = 0.4

    d_width = double_interval_censored(delay, pe; upper = 10, interval = 1)
    pc_width = PrimaryConditional(d_width, p)
    draws = [rand(rng, pc_width) for _ in 1:200]
    @test all(isinteger, draws)
    @test all(y -> insupport(pc_width, y), draws)
    @test all(y -> isfinite(logpdf(pc_width, y)), draws)

    b = [0.0, 1.0, 2.5, 4.0, 7.0, 10.0]
    d_bounds = interval_censored(
        truncated(primary_censored(delay, pe); upper = 8.0), b
    )
    pc_bounds = PrimaryConditional(d_bounds, p)
    draws_b = [rand(rng, pc_bounds) for _ in 1:200]
    @test all(in(b), draws_b)
    @test all(<(8.0), draws_b)
    @test all(y -> isfinite(logpdf(pc_bounds, y)), draws_b)

    d_trunc = double_interval_censored(delay, pe; upper = 10)
    draws_t = [rand(rng, PrimaryConditional(d_trunc, p)) for _ in 1:200]
    @test all(y -> p <= y <= 10.0, draws_t)
end

@testitem "batched latent logpdf matches per-record conditionals" begin
    using Distributions

    delay = Gamma(2.0, 1.5)
    pe = Uniform(0.0, 1.0)
    ps = [0.1, 0.4, 0.8]
    per_record(d, ys) = sum(
        logpdf(PrimaryConditional(d, p), y) for (p, y) in zip(ps, ys)
    )

    # Truncated-only pipeline: continuous observed times.
    d_trunc = double_interval_censored(delay, pe; upper = 10)
    ys_t = [2.3, 4.1, 6.7]
    @test logpdf(PrimaryConditional(latent(d_trunc), ps), ys_t) ≈ per_record(
        d_trunc, ys_t
    )

    # Arbitrary boundaries: scored per record through the scalar conditional.
    b = [0.0, 1.0, 2.5, 4.0, 7.0, 10.0]
    d_bounds = interval_censored(primary_censored(delay, pe), b)
    ys_b = [1.0, 2.5, 4.0]
    @test logpdf(
        PrimaryConditional(latent(d_bounds), ps), ys_b
    ) ≈ per_record(d_bounds, ys_b)
end
