# Set-up shared by the test items: the usual delay and window, exact answers
# to compare with, and checks that hold for any law.

@testsnippet CensoringSetup begin
    using CensoredDistributions: get_primary_event
    using Distributions
    using QuadGK: quadgk
    using Random
    using Statistics

    const DAY = Uniform(0, 1)
    const DELAY = LogNormal(1.5, 0.75)
    daily(delay = DELAY, window = DAY; kwargs...) =
        double_interval_censored(delay, window; interval = 1, kwargs...)

    # The survival of `Gamma(2, θ)` plus a uniform day, for `x >= 1`. In
    # `BigFloat` it keeps its digits however far `x` is into the tail.
    function gamma_day_sf(x; θ = big(3) / 2)
        part(a) = θ * (2 + a / θ) * exp(-a / θ)
        return part(big(x) - 1) - part(big(x))
    end

    # The average of `f(p)` over a primary event, split at any `breaks`.
    function average_over(f, primary; breaks = (), rtol = 1.0e-10)
        lo, hi = extrema(primary)
        inner = sort([b for b in unique(breaks) if lo < b < hi])
        weighted(p) = pdf(primary, p) * f(p)
        return first(quadgk(weighted, lo, inner..., hi; rtol))
    end

    # Whether draws follow the law's cdf. The largest gap between the two is
    # below `1.95 / √n` in 99.9% of samples from a continuous law, and in more
    # from a discrete one.
    function follows_cdf(d, draws)
        xs = sort(draws)
        n = length(xs)
        gap = maximum(unique(xs)) do x
            at_most = searchsortedlast(xs, x) / n
            return abs(at_most - cdf(d, x))
        end
        return gap < 1.95 / sqrt(n)
    end
end

@testsnippet CensoredLaws begin
    using ConvolvedDistributions: ExponentiallyTilted
    # One law for each way of building one, over delays with bounded, positive
    # and unbounded support.
    const CENSORED_LAWS = [
        primary_censored(Gamma(2.0, 1.5), DAY),
        primary_censored(LogNormal(1.0, 0.5), Uniform(0.5, 1.5)),
        primary_censored(LogNormal(3.5, 1.5), Uniform(1, 2)),
        primary_censored(LogNormal(10.0, 5.0), DAY),
        primary_censored(Exponential(2.0), Uniform(0, 2)),
        primary_censored(Weibull(1.5, 2.0), Uniform(0, 0.5)),
        primary_censored(Uniform(0.0, 1.0), Uniform(2.0, 5.0)),
        primary_censored(Gamma(2.0, 1.0), Uniform(-2.0, 0.0)),
        primary_censored(Normal(0, 1), DAY),
        primary_censored(Logistic(0, 1), DAY),
        primary_censored(Cauchy(0, 1), DAY),
        primary_censored(DELAY, ExponentiallyTilted(0.0, 2.0, 1.5)),
        primary_censored(Gamma(2.0, 1.0), ExponentiallyTilted(0.0, 2.0, -1.2)),
        truncated(primary_censored(Gamma(2.0, 1.0), DAY), 1.0, 10.0),
        truncated(primary_censored(LogNormal(3.5, 1.5), Uniform(1, 2)), 3, 10),
        daily(Gamma(2.0, 1.5)),
        daily(LogNormal(1.0, 0.5)),
        interval_censored(Normal(5, 2), 1.0),
        interval_censored(Logistic(0, 1), 1.0),
        interval_censored(Gamma(3, 1), 0.5),
        interval_censored(LogNormal(1, 0.5), 0.25),
        interval_censored(Exponential(1), 2.0),
        interval_censored(truncated(Exponential(1.0), 0.0, 10.0), 0.5),
        interval_censored(truncated(Normal(0, 1), -2, 2), 0.25),
        interval_censored(truncated(Normal(0, 1); lower = 0), [0.0, 2.0, 5.0]),
        interval_censored(truncated(Normal(5, 2); lower = 2), [2.0, 4.0]),
        interval_censored(
            truncated(Normal(0, 2); lower = -5), [-5.0, -2.0, 1.0, 4.0]
        ),
        interval_censored(Gamma(2, 1), [0.0, 1.0, 3.0, 6.0]),
        interval_censored(Exponential(0.5), [-1.0, 1.0, 4.0]),
        interval_censored(truncated(Normal(0, 1), -2, 3), [-2.0, 0.0, 2.0]),
        interval_censored(
            primary_censored(Weibull(2.0, 1.5), Uniform(0, 0.5)),
            [0.0, 1.0, 2.5, 5.0, 10.0]
        ),
        double_interval_censored(LogNormal(1, 0.5), DAY; upper = 10),
        double_interval_censored(Exponential(1), DAY; interval = 0.5),
        double_interval_censored(Normal(0, 1), DAY; upper = 10, interval = 1),
        double_interval_censored(
            Weibull(2, 1), Uniform(0, 0.5);
            lower = 1.0, upper = 8.0, interval = 0.25
        ),
        double_interval_censored(
            Gamma(2.0, 1.5), ExponentiallyTilted(0.0, 1.5, -0.8); upper = 8.0
        ),
    ]

    # A grid over the bulk of the support, past both of its ends.
    function grid(d)
        lo = isfinite(minimum(d)) ? minimum(d) - 1.0 : -6.0
        hi = isfinite(maximum(d)) ? maximum(d) + 1.0 : 12.0
        return range(lo, hi; length = 41)
    end
end
