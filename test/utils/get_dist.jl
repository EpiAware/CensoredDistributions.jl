@testitem "get_dist peels one censoring layer" begin
    using Distributions

    delay = LogNormal(1.5, 0.75)
    pc = primary_censored(delay, Uniform(0, 1))
    @test @inferred(get_dist(pc)) === delay

    @test @inferred(get_dist(interval_censored(delay, 1.0))) === delay
    @test get_dist(interval_censored(delay, [0.0, 1.0, 5.0])) === delay
    @test get_dist(interval_censored(pc, 1.0)) === pc

    # A truncated delay inside primary censoring is the delay.
    trunc_delay = truncated(delay; upper = 10.0)
    @test get_dist(primary_censored(trunc_delay, Uniform(0, 1))) === trunc_delay

    # The latent forms read through the whole pipeline to the delay.
    dic = double_interval_censored(
        delay, Uniform(0, 1); upper = 10, interval = 1
    )
    @test get_dist(latent(dic)) === delay
    @test get_dist(PrimaryConditional(dic, 0.5)) === delay
end

@testitem "get_dist_recursive and get_primary_event read a pipeline" begin
    using CensoredDistributions: get_primary_event
    using ConvolvedDistributions: get_dist_recursive
    using Distributions

    delay = Gamma(2.0, 1.5)
    primary = Uniform(0, 2)
    for kwargs in (
            (;), (; upper = 10), (; lower = 0.1), (; interval = 1),
            (; lower = 0.1, upper = 10, interval = 1),
        )
        d = double_interval_censored(delay, primary; kwargs...)
        @test @inferred(get_dist_recursive(d)) === delay
        @test get_primary_event(d) === primary
        @test get_primary_event(latent(d)) === primary
    end
end
