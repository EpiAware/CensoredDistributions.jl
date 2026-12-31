@doc """
    ADFixtures

Shared AD gradient scenarios and backend metadata for CensoredDistributions.
Used by `test/ad/runtests.jl`, `benchmark/src/ad_gradients.jl`, and the
docs tutorial `docs/src/benchmarks/ad-comparison.jl`.

The reference gradient is computed with `ForwardDiff`.
"""
module ADFixtures

__precompile__(false)

using CensoredDistributions
using ConvolvedDistributions: ConvolvedDistributions, ExponentiallyTilted,
    logmass
using ModifiedDistributions: weight, thin, affine, modify, gate,
    piecewise_effect, LogLink
using Distributions: Distributions, MixtureModel, mean, var, skewness,
    kurtosis, Gamma, LogNormal,
    Weibull, Uniform, Normal, Pareto, Poisson, NegativeBinomial, Binomial,
    Exponential, Dirac, censored, truncated, pdf, logpdf, ccdf, logccdf, cdf,
    logcdf, quantile
using ADTypes: ADTypes, AutoForwardDiff, AutoReverseDiff, AutoMooncake,
    AutoMooncakeForward, AutoEnzyme
using DifferentiationInterface: DifferentiationInterface, Constant
using EpiAwareADTools: truncated_ad_safe
import ForwardDiff, ReverseDiff, Mooncake, Enzyme
import DifferentiationInterfaceTest as DIT

export scenarios, backends, working_backends, broken_backends,
    broken_scenario_names, backend_broken_scenarios

function _reference(f, θ, contexts)
    return DifferentiationInterface.gradient(
        f, AutoForwardDiff(), θ, contexts...
    )
end

@doc """
    working_backends()

AD backends that compute correct gradients on at least one scenario.
"""
function working_backends()
    return [
        (name = "ForwardDiff", backend = AutoForwardDiff()),
        (
            name = "ReverseDiff (tape)",
            backend = AutoReverseDiff(compile = false),
        ),
        (
            name = "ReverseDiff (compiled)",
            backend = AutoReverseDiff(compile = true),
        ),
        (
            name = "Mooncake reverse",
            backend = AutoMooncake(config = nothing),
        ),
        (name = "Mooncake forward", backend = AutoMooncakeForward()),
        # Strict Enzyme: no runtime activity and no `function_annotation`,
        # because the differentiated functions capture no data (see
        # `scenarios`).
        (name = "Enzyme reverse", backend = AutoEnzyme(mode = Enzyme.Reverse)),
        (name = "Enzyme forward", backend = AutoEnzyme(mode = Enzyme.Forward)),
    ]
end

@doc """
    broken_backends()

AD backends that fail on at least some scenarios. `check_broken` in
`test/ad/setup.jl` runs each through plain
`DifferentiationInterface.gradient` and marks the scenarios that do
work as passing, so a partially-working backend is not forced to be
all-or-nothing.
"""
function broken_backends()
    return NamedTuple{(:name, :backend)}[]
end

@doc """
    backends()

Union of [`working_backends`](@ref) and [`broken_backends`](@ref).
"""
backends() = vcat(working_backends(), broken_backends())

@doc """
    broken_scenario_names()

Scenario names that fail for every backend (universal scenario-level
failures). Returns a `Vector{String}`.
"""
function broken_scenario_names()
    return String[]
end

@doc """
    backend_broken_scenarios()

Per-backend scenario names that fail even though the backend works on
other scenarios. Returns a `Dict{String, Set{String}}` keyed on the
backend `name` from [`working_backends`](@ref).

"""
function backend_broken_scenarios()
    return Dict{String, Set{String}}(
        "ForwardDiff" => Set{String}(),
        "ReverseDiff (tape)" => Set{String}(),
        "ReverseDiff (compiled)" => Set{String}(),
        "Mooncake reverse" => Set{String}(),
        "Mooncake forward" => Set{String}(),
        "Enzyme reverse" => Set{String}(),
        "Enzyme forward" => Set{String}()
    )
end

@doc """
    gradient_tolerance()

Tolerance for every backend's gradient against the ForwardDiff reference.
"""
gradient_tolerance() = (; rtol = 1.0e-5, atol = 1.0e-6)

# The functions that finite differences check these scenarios against. The first
# holds an impossible record, so its value is `-Inf` and a difference is `NaN`.
# Its gradient should be that of the other record alone.
function reference_function_overrides()
    return Dict{String, Function}(
        "DoubleIntervalCensored Pareto+Uniform zero mass" =>
            (θ, obs) -> _daily_score(Pareto)(θ, first(obs)),
        # Moving a boundary past a value on it moves the value to another
        # interval, so the masses are written out with each value where it is.
        "IntervalCensored Gamma values on fitted boundaries" =>
            (θ, obs) -> begin
            delay = Gamma(θ[1], θ[2])
            middle = cdf(delay, θ[5]) - cdf(delay, θ[4])
            return logcdf(delay, θ[4]) + 2 * log(middle) +
                logccdf(delay, θ[5])
        end,
    )
end

# A Gamma held by its mean and shape, as a user's own law might be.
struct GammaByMean{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    mean::T
    shape::T
end
_family(d::GammaByMean) = Gamma(d.shape, d.mean / d.shape)
Distributions.params(d::GammaByMean) = (d.mean, d.shape)
Distributions.partype(::GammaByMean{T}) where {T} = T
Distributions.minimum(::GammaByMean) = 0.0
Distributions.maximum(::GammaByMean) = Inf
Distributions.quantile(d::GammaByMean, p::Real) =
    Distributions.quantile(_family(d), p)
for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf)
    @eval Distributions.$f(d::GammaByMean, x::Real) =
        Distributions.$f(_family(d), x)
end
ConvolvedDistributions.has_native_law(d::GammaByMean) =
    d.mean > 0 && d.shape > 0
ConvolvedDistributions.native_law(d::GammaByMean) = _family(d)

# A law that Distributions does not have, with its partial means.
struct Lomax{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    shape::T
    scale::T
end
Distributions.partype(::Lomax{T}) where {T} = T
Distributions.params(d::Lomax) = (d.shape, d.scale)
Distributions.minimum(d::Lomax) = zero(d.scale)
Distributions.maximum(d::Lomax) = oftype(d.scale, Inf)
function Distributions.logpdf(d::Lomax, x::Real)
    x < 0 && return oftype(d.scale, -Inf)
    return log(d.shape / d.scale) - (d.shape + 1) * log1p(x / d.scale)
end
Distributions.pdf(d::Lomax, x::Real) = exp(Distributions.logpdf(d, x))
Distributions.logccdf(d::Lomax, x::Real) =
    -d.shape * log1p(max(x, 0) / d.scale)
Distributions.ccdf(d::Lomax, x::Real) = exp(Distributions.logccdf(d, x))
Distributions.cdf(d::Lomax, x::Real) = -expm1(Distributions.logccdf(d, x))
Distributions.logcdf(d::Lomax, x::Real) = log(Distributions.cdf(d, x))
Distributions.quantile(d::Lomax, p::Real) =
    d.scale * expm1(-log1p(-p) / d.shape)
function _mean_above(d::Lomax, t)
    s = max(t, 0)
    return (s + (d.scale + s) / (d.shape - 1)) * Distributions.ccdf(d, s)
end
ConvolvedDistributions.upper_partial_expectation(d::Lomax) =
    t -> _mean_above(d, t)
ConvolvedDistributions.partial_expectation(d::Lomax) =
    t -> _mean_above(d, 0) - _mean_above(d, t)

# The score of a delay of type `D` plus a uniform day. A closure over `D` in a
# loop would lose its type, and then Enzyme forward can be silently wrong.
_day_score(::Type{D}) where {D} = (θ, obs) -> sum(
    x -> logpdf(primary_censored(D(θ[1], θ[2]), Uniform(0.0, 1.0)), x), obs
)
_daily_score(::Type{D}) where {D} = (θ, obs) -> sum(
    x -> logpdf(
        double_interval_censored(
            D(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1.0
        ), x
    ), obs
)

@doc """
    benchmark_scenario_names()

The scenarios that the docs page on AD backends measures, one for each main
kind of model.
Measuring every scenario takes longer than a docs build is allowed.
"""
benchmark_scenario_names() = [
    # One censored event, by its formula and by quadrature.
    "PrimaryCensored LogNormal+Uniform analytical",
    "PrimaryCensored Gamma+Uniform numerical",
    # Both events censored, for one record and for many.
    "DoubleIntervalCensored LogNormal",
    "DoubleIntervalCensored LogNormal batched logpdf",
    # An upper bound for every record, and one for each.
    "DoubleIntervalCensored Gamma+Uniform truncated batched grid",
    "DoubleIntervalCensored Gamma per-record upper",
    # A fitted window, and the latent form.
    "DoubleIntervalCensored Gamma+Uniform fitted window batched",
    "Latent double_interval_censored LogNormal batched logpdf",
]

@doc """
    replay_points()

Points at which to record and replay a compiled ReverseDiff tape, for the
scenarios whose own point does not test the replay.
"""
replay_points() = Dict(
    # About 1000 scales into a tail at the scenario's own point, and near the
    # centre at these.
    "DoubleIntervalCensored Normal+Uniform far record" =>
        [[500.0, 200.0], [300.0, 250.0]],
    "DoubleIntervalCensored Normal far truncation" =>
        [[500.0, 200.0], [300.0, 250.0]],
    # A record is impossible where the tape is recorded.
    "DoubleIntervalCensored Pareto+Uniform zero mass" =>
        [[1.5, 0.5], [2.5, 0.4]],
    # One component has no weight where the tape is recorded.
    "PrimaryCensored mixture+Uniform" =>
        [[2.0, 1.5, 1.2, 0.0], [2.0, 1.5, 1.2, 0.3]],
    "DoubleIntervalCensored mixture+Uniform batched" =>
        [[2.0, 1.5, 1.2, 0.0], [2.0, 1.5, 1.2, 0.3]],
    # The mass kept by the primary event's bounds is far in a tail at the
    # second point.
    "PrimaryCensored LogNormal+truncNormal numerical" =>
        [[1.0, 0.75, 0.5], [10.0, 7.5, 5.0]],
)

@doc """
    _sum_records(f, θ, xs, ns)

Sum `f(θ, xs[i], ns[i])` over records with a plain loop.
Strict Enzyme rejects a closure that holds constant data next to active
parameters, so `f` takes each record as arguments and captures nothing.
The two columns are named arguments because splatting them can leave each
record a dynamic call, which Mooncake is slow to differentiate.
"""
function _sum_records(f, θ, xs, ns)
    acc = f(θ, first(xs), first(ns))
    for i in 2:length(xs)
        acc += f(θ, xs[i], ns[i])
    end
    return acc
end

@doc """
    scenarios(; with_reference::Bool = false, category::Symbol = :marginal)

Return a `Vector{DIT.Scenario{:gradient, :out}}`. When
`with_reference = true`, each scenario's `res1` is populated with a
ForwardDiff reference gradient (see module docstring for rationale).
All scenarios sit in one group, so `category` is accepted for the
EpiAwarePackageTools AD harness contract but unused.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    obs = [0.5, 1.2, 2.5, 3.8, 5.1]
    obs_int = [0.0, 1.0, 2.0, 3.0, 4.0]
    boundaries = [0.0, 1.5, 3.0, 5.0, 10.0]
    obs_int_gamma = [0.5, 2.0, 4.0, 7.0]
    obs_double = [1.0, 2.0, 3.0, 4.0, 5.0]
    obs_tail = [3.0, 20.0, 50.0, 60.0]

    out = DIT.Scenario{:gradient, :out}[]
    skip_ref = Set(broken_scenario_names())

    function _push!(name, f, θ₀, contexts)
        # Globally-broken scenarios may break the reference backend
        # itself. Construct them without res1 so the test
        # runner can still mark them broken without erroring here.
        res1 = (with_reference && !(name in skip_ref)) ?
            _reference(f, θ₀, contexts) : nothing
        # Prepare at the real parameter point with the real data
        # contexts. DIT's defaults `zero(x)` and `zero_contexts` would
        # build e.g. `Gamma(0, 0)` and trip the `α > 0` domain assertion.
        prep_args = (; x = θ₀, contexts = contexts)
        return push!(
            out,
            res1 === nothing ?
                DIT.Scenario{:gradient, :out}(
                    f, θ₀, contexts...; prep_args = prep_args, name = name
                ) :
                DIT.Scenario{:gradient, :out}(
                    f, θ₀, contexts...;
                    res1 = res1, prep_args = prep_args, name = name
                )
        )
    end

    # Observation data is passed as a `Constant` DI context, not captured
    # in a closure, so the differentiated function holds no active fields.
    # Enzyme then needs no `function_annotation = Duplicated`, the call is
    # faster, and it is more portable across backends. Each function
    # references only its `θ` argument, the passed-in data, and
    # module-level constructors.
    #
    # Delay distributions are still written as literals rather than a
    # captured `ctor::Type`. Capturing a distribution `Type` in a function
    # that also makes a keyword call (`method = ...`) trips an upstream
    # Enzyme forward-mode "mixed activity for jl_new_struct" limitation:
    # the keyword-call lowering builds a struct mixing the active
    # `Type` and `Vector` fields with the inactive solver-method argument.
    # Literal constructors avoid the captured-`Type` field, so Enzyme
    # forward differentiates every scenario; the analytical/numerical split
    # and math are unchanged.
    #
    # Numeric scenarios use the type-stable `method = NumericSolver()`
    # route. `NumericSolver` is
    # qualified because these fixtures are also staged against the `main`
    # baseline during benchmarking; `benchmark/src/ad_gradients.jl` guards
    # scenario construction so that baseline (which lacks the `method`
    # keyword) skips the AD suite instead of aborting.
    _push!(
        "PrimaryCensored Gamma+Uniform analytical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(Gamma(θ[1], θ[2]), Uniform(0.0, 1.0)), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs),)
    )
    _push!(
        "PrimaryCensored Gamma+Uniform numerical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    method = CensoredDistributions.NumericSolver()
                ), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs),)
    )
    _push!(
        "PrimaryCensored LogNormal+Uniform analytical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0)),
                x
            ),
            obs
        ),
        [1.0, 0.75], (Constant(obs),)
    )
    _push!(
        "PrimaryCensored LogNormal+Uniform numerical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                    method = CensoredDistributions.NumericSolver()
                ), x
            ),
            obs
        ),
        [1.0, 0.75], (Constant(obs),)
    )
    _push!(
        "PrimaryCensored Weibull+Uniform analytical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(Weibull(θ[1], θ[2]), Uniform(0.0, 1.0)), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs),)
    )
    # A mixture delay with a fitted weight.
    mixture(θ) = MixtureModel(
        [Gamma(θ[1], θ[2]), Gamma(θ[3], 1.0)], [θ[4], 1 - θ[4]]
    )
    _push!(
        "PrimaryCensored mixture+Uniform",
        (θ, obs) -> sum(
            x -> logpdf(primary_censored(mixture(θ), Uniform(0.0, 1.0)), x), obs
        ),
        [2.0, 1.5, 1.2, 0.3], (Constant(obs),)
    )
    # A component that starts after some of the observations.
    _push!(
        "PrimaryCensored mixture+Uniform impossible component",
        (θ, obs) -> sum(
            x -> logpdf(
                primary_censored(
                    MixtureModel(
                        [Pareto(θ[1], 0.5), Pareto(θ[2], 2.0)],
                        [θ[3], 1 - θ[3]]
                    ), Uniform(0.0, 1.0)
                ), x
            ), obs
        ),
        [2.0, 3.0, 0.3], (Constant([1.2, 3.5]),)
    )
    _push!(
        "DoubleIntervalCensored mixture+Uniform batched",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    mixture(θ), Uniform(0.0, 1.0); upper = 20, interval = 1
                ), obs
            )
        ),
        [2.0, 1.5, 1.2, 0.3], (Constant([0.0, 3.0, 8.0]),)
    )
    # The survival and CDF of a law truncated from below, with the bound in
    # the body of the delay and far in its tail.
    for (label, f) in (
            ("logccdf", logccdf), ("logcdf", logcdf), ("ccdf", ccdf),
            ("cdf", cdf),
        )
        _push!(
            "Truncated PrimaryCensored Gamma+Uniform $label",
            (θ, obs) -> sum(obs) do (lower, x)
                f(
                    truncated(
                        primary_censored(Gamma(θ[1], θ[2]), Uniform(0.0, 1.0));
                        lower
                    ), x
                )
            end,
            [2.0, 1.5], (Constant([(2.0, 12.0), (30.0, 33.0)]),)
        )
    end
    # A law of its own for each record: a group effect on the delay, and a
    # truncation point set by the date of the primary event.
    _push!(
        "DoubleIntervalCensored LogNormal one law per record",
        (θ, ys, uppers, groups) -> begin
            total = zero(eltype(θ))
            for i in eachindex(ys, uppers, groups)
                law = double_interval_censored(
                    LogNormal(θ[groups[i]], θ[4]), Uniform(0.0, 1.0);
                    upper = uppers[i], interval = 1
                )
                total += logpdf(law, ys[i])
            end
            return total
        end,
        [1.1, 1.3, 1.6, 0.55],
        (
            Constant(repeat([0, 1, 2, 3, 4, 6, 9, 14], 12)),
            Constant(repeat([60, 40, 25, 18], 24)),
            Constant(repeat([1, 2, 3], 32)),
        )
    )
    # A whole delay distribution, as a renewal model convolves with. Most of its
    # days are far in the tail.
    _push!(
        "DoubleIntervalCensored LogNormal sixty days",
        (θ, days) -> sum(
            log1p.(
                days .* pdf(
                    double_interval_censored(
                        LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1
                    ), days
                )
            )
        ),
        [1.5, 0.5], (Constant(collect(0.0:60.0)),)
    )
    # Truncated through the hook that types its bounds with `partype`.
    _push!(
        "IntervalCensored truncated_ad_safe PrimaryCensored fitted window",
        (θ, obs) -> begin
            law = primary_censored(Gamma(θ[1], θ[2]), Uniform(0, θ[3]))
            law = truncated_ad_safe(law, nothing, 10.0)
            sum(logpdf(interval_censored(law, 1.0), obs))
        end,
        [2.0, 1.0, 1.3], (Constant([1.0, 3.0, 7.0]),)
    )
    # Boundaries and widths that are themselves fitted.
    _push!(
        "IntervalCensored Gamma fitted boundaries batched",
        (θ, obs) -> sum(
            logpdf(interval_censored(Gamma(θ[1], θ[2]), [0.0, θ[3], θ[4]]), obs)
        ),
        [2.0, 1.5, 1.5, 4.0], (Constant([0.0, 2.0, 4.5]),)
    )
    # Every value is on a fitted boundary, the first at the delay's lower end.
    _push!(
        "IntervalCensored Gamma values on fitted boundaries",
        (θ, obs) -> begin
            d = interval_censored(Gamma(θ[1], θ[2]), [θ[3], θ[4], θ[5]])
            sum(logpdf(d, obs)) + logpdf(d, obs[2])
        end,
        [2.0, 1.5, 0.0, 3.0, 8.0], (Constant([0.0, 3.0, 8.0]),)
    )
    _push!(
        "IntervalCensored Normal boundaries from -Inf",
        (θ, obs) -> begin
            d = interval_censored(Normal(θ[1], θ[2]), [-Inf, -5.0, 0.0, 9.0])
            sum(logpdf(d, obs)) + logpdf(d, obs[1])
        end,
        [1.5, 4.0], (Constant([-Inf, -5.0, 0.0, 9.0]),)
    )
    _push!(
        "DoubleIntervalCensored LogNormal boundaries",
        (θ, obs) -> begin
            d = double_interval_censored(
                LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                upper = 12.0, interval = [0, 1, 2, 7, 14]
            )
            sum(logpdf(d, obs)) + logpdf(d, obs[1])
        end,
        [1.5, 0.75], (Constant([1.0, 2.0, 7.0]),)
    )
    _push!(
        "DoubleIntervalCensored Gamma+Uniform fitted width batched",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = θ[3]
                ), obs
            )
        ),
        [2.0, 1.5, 1.3], (Constant([3.3, 7.2]),)
    )
    # A width that puts a value on an edge of the window.
    _push!(
        "DoubleIntervalCensored Gamma+Uniform fitted width at the window",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = θ[3]
                ), obs
            )
        ),
        [2.0, 1.5, 1.0], (Constant([3.3, 7.2]),)
    )
    # A window fitted at the length of a day, so that two edges of each day
    # read the delay at the same point.
    _push!(
        "DoubleIntervalCensored Gamma+Uniform fitted window batched",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, θ[3]); interval = 1
                ), obs
            )
        ),
        [2.0, 1.5, 1.0], (Constant([0.0, 1.0, 2.0, 3.0]),)
    )
    # A fitted bound on the edge of a day.
    _push!(
        "DoubleIntervalCensored Gamma+Uniform fitted upper on a day edge",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = θ[3], interval = 1
                ), obs
            )
        ),
        [2.0, 1.5, 10.0], (Constant([1.0, 3.0, 7.0]),)
    )
    _push!(
        "PrimaryCensored LogNormal truncated at the window width",
        (θ, obs) -> begin
            law = primary_censored(LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0))
            sum(x -> logpdf(truncated(law; lower = θ[3]), x), obs)
        end,
        [1.0, 0.75, 1.0], (Constant([3.0, 5.0]),)
    )
    _push!(
        "IntervalCensored truncated Gamma",
        (θ, obs) -> sum(
            logpdf(
                interval_censored(
                    truncated_ad_safe(Gamma(θ[1], θ[2]), nothing, 10.0), 1.0
                ), obs
            )
        ),
        [2.0, 1.5], (Constant([1.0, 3.0, 7.0]),)
    )
    # A law that is computed as another, for days scored together.
    _push!(
        "DoubleIntervalCensored Gamma held by its mean",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    GammaByMean(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 15.0, interval = 1.0
                ), obs
            )
        ),
        [3.0, 2.0], (Constant([0.0, 2.0, 3.0, 9.0]),)
    )
    _push!(
        "DoubleIntervalCensored law of your own",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Lomax(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 30.0, interval = 1.0
                ), obs
            )
        ),
        [3.0, 6.0], (Constant([0.0, 2.0, 3.0, 9.0]),)
    )
    # A fixed delay, which moves the primary event.
    _push!(
        "DoubleIntervalCensored fixed delay",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Dirac(θ[1]), ExponentiallyTilted(0.0, 1.0, θ[2]);
                    upper = 6.0, interval = 1.0
                ), obs
            )
        ),
        [2.3, 0.8], (Constant([2.0, 3.0, 3.0]),)
    )
    # Day 0 left out by a bound between two days.
    for (label, cut) in (
            ("truncated", truncated), ("truncated_ad_safe", truncated_ad_safe),
        )
        _push!(
            "DoubleIntervalCensored Gamma days kept by $label",
            (θ, obs) -> begin
                law = double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1
                )
                kept = cut(law, 0.5, nothing)
                return sum(x -> logpdf(kept, x), obs)
            end,
            [2.0, 1.5], (Constant([1.0, 3.0, 7.0]),)
        )
    end
    # A delay with mass on its bounds.
    _push!(
        "DoubleIntervalCensored censored LogNormal",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    censored(LogNormal(θ[1], θ[2]); lower = 0.5, upper = 3.0),
                    Uniform(0.0, 1.0); interval = 1
                ), obs
            )
        ),
        [1.0, 0.75], (Constant([0.0, 1.0, 2.0, 3.0]),)
    )
    _push!(
        "PrimaryCensored Weibull+Uniform numerical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    Weibull(θ[1], θ[2]), Uniform(0.0, 1.0);
                    method = CensoredDistributions.NumericSolver()
                ), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs),)
    )
    # Every parameter of the delay and of the primary event window.
    _push!(
        "PrimaryCensored LogNormal+Uniform every parameter",
        (θ, obs) -> sum(
            x -> logpdf(
                primary_censored(LogNormal(θ[1], θ[2]), Uniform(θ[3], θ[4])), x
            ),
            obs
        ),
        [1.5, 0.75, 0.1, 1.3], (Constant(obs),)
    )
    _push!(
        "DoubleIntervalCensored Gamma+Uniform every parameter",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(θ[3], θ[4]);
                    upper = 30, interval = 1
                ), obs
            )
        ),
        [2.0, 1.5, 0.1, 1.3], (Constant([2.0, 5.0, 9.0, 15.0]),)
    )

    # An observation one window width past zero reads the delay CDF at zero.
    for (label, delay, θ) in (
            ("Gamma", Gamma, [2.0, 1.5]),
            ("Gamma shape below one", Gamma, [0.5, 1.5]),
            ("LogNormal", LogNormal, [1.5, 0.75]),
            ("Weibull", Weibull, [2.0, 1.5]),
            ("Weibull shape below one", Weibull, [0.5, 1.5]),
        )
        _push!(
            "PrimaryCensored $(label)+Uniform at the window width",
            _day_score(delay), θ, (Constant([1.0, 2.0]),)
        )
    end
    # An observation before the window ends.
    _push!(
        "PrimaryCensored Exponential+Uniform inside the window",
        (θ, obs) -> sum(
            x -> logpdf(
                primary_censored(Exponential(θ[1]), Uniform(0.0, 1.0)), x
            ), obs
        ),
        [2.0], (Constant([0.5, 2.0]),)
    )

    # ExponentiallyTilted primary event, with the scalar `r` parameter of
    # the prior included in θ (as θ[3]). Exercises gradient flow through
    # both the delay distribution params and the primary event's tilt
    # parameter. Each delay uses the tilted-window closed form (Gamma) or
    # series (LogNormal, Weibull) below the median and quadrature above
    # it. Written as literal constructors rather than a captured
    # `ctor::Type` loop, for the reason above.
    _push!(
        "PrimaryCensored Gamma+ExponentiallyTilted closed form",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    Gamma(θ[1], θ[2]),
                    ExponentiallyTilted(0.0, 1.0, θ[3])
                ), x
            ),
            obs
        ),
        [2.0, 1.5, 0.5], (Constant(obs),)
    )
    _push!(
        "PrimaryCensored LogNormal+ExponentiallyTilted series",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    LogNormal(θ[1], θ[2]),
                    ExponentiallyTilted(0.0, 1.0, θ[3])
                ), x
            ),
            obs
        ),
        [1.0, 0.75, 0.5], (Constant(obs),)
    )
    _push!(
        "PrimaryCensored Weibull+ExponentiallyTilted series",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    Weibull(θ[1], θ[2]),
                    ExponentiallyTilted(0.0, 1.0, θ[3])
                ), x
            ),
            obs
        ),
        [2.0, 1.5, 0.5], (Constant(obs),)
    )

    # Far upper tail of a tilted primary: interval masses there
    # difference survival functions, as the CDFs round to one. The batched
    # form runs the cached-boundary path.
    _push!(
        "DoubleIntervalCensored Gamma+ExponentiallyTilted upper tail",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), ExponentiallyTilted(0.0, 1.0, θ[3]);
                    interval = 1.0
                ), x
            ),
            obs
        ),
        [2.0, 1.5, 0.5], (Constant(obs_tail),)
    )
    _push!(
        "DoubleIntervalCensored Gamma+ExponentiallyTilted upper tail batched",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), ExponentiallyTilted(0.0, 1.0, θ[3]);
                    interval = 1.0
                ),
                obs
            )
        ),
        [2.0, 1.5, 0.5], (Constant(obs_tail),)
    )

    # Interval masses that underflow in either tail, scored from the log tail
    # probabilities, one at a time and batched.
    obs_underflow = [-50.0, 4.0, 60.0]
    _push!(
        "IntervalCensored Normal underflow",
        (θ, obs) -> sum(
            x -> logpdf(interval_censored(Normal(θ[1], θ[2]), 1.0), x), obs
        ),
        [3.0, 1.0], (Constant(obs_underflow),)
    )
    _push!(
        "IntervalCensored Normal underflow batched",
        (θ, obs) ->
        sum(logpdf(interval_censored(Normal(θ[1], θ[2]), 1.0), obs)),
        [3.0, 1.0], (Constant(obs_underflow),)
    )
    # A record far in the tail has a log mass though its mass underflows. One
    # before the delay can end has none, and adds nothing to the gradient.
    for (name, law, x, days) in (
            ("Normal+Uniform far record", Normal, [3.0, 1.0], [4.0, 1.0e3]),
            ("Pareto+Uniform zero mass", Pareto, [2.0, 3.0], [8.0, 1.0]),
        )
        _push!(
            "DoubleIntervalCensored $name", _daily_score(law), x,
            (Constant(days),)
        )
    end
    # Truncated from below where the CDF has rounded to one.
    for (suffix, interval, upper) in (
            ("continuous", nothing, nothing), ("daily", 1.0, nothing),
            ("daily with an upper bound", 1.0, 107.0),
        )
        _push!(
            "DoubleIntervalCensored Gamma+Uniform far lower bound " * suffix,
            (θ, obs) -> _sum_records(
                (θ, x, l) -> logpdf(
                    double_interval_censored(
                        Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                        lower = l, upper = upper, interval = interval
                    ), x
                ),
                θ, obs, [60.0, 100.0]
            ),
            [2.0, 1.5], (Constant([62.0, 102.0]),)
        )
    end
    # Count laws grouped into weeks. The last week lies in the upper tail.
    weeks = [0.0, 7.0, 21.0]
    _push!(
        "IntervalCensored Poisson weekly",
        (θ, obs) -> sum(logpdf(interval_censored(Poisson(θ[1]), 7), obs)) +
            logccdf(interval_censored(Poisson(θ[1]), 7), 14.0),
        [9.0], (Constant(weeks),)
    )
    _push!(
        "IntervalCensored NegativeBinomial weekly",
        (θ, obs) -> sum(
            logpdf(interval_censored(NegativeBinomial(θ[1], θ[2]), 7), obs)
        ),
        [3.0, 0.2], (Constant(weeks),)
    )
    _push!(
        "IntervalCensored Binomial weekly",
        (θ, obs) -> sum(logpdf(interval_censored(Binomial(30, θ[1]), 7), obs)),
        [0.3], (Constant(weeks),)
    )
    # Truncated inside the last week.
    _push!(
        "IntervalCensored truncated Poisson weekly",
        (θ, obs) -> sum(
            logpdf(
                interval_censored(
                    truncated_ad_safe(Poisson(θ[1]); upper = 24), 7
                ), obs
            )
        ),
        [9.0], (Constant(weeks),)
    )
    # A batch with every record below the median, so that no survival function
    # is evaluated.
    _push!(
        "DoubleIntervalCensored Gamma+Uniform batch below the median",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1.0
                ), obs
            )
        ) + sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 15.0, interval = 1.0
                ), obs
            )
        ),
        [3.0, 1.5], (Constant([0.0, 1.0, 2.0]),)
    )
    # A truncation that keeps a mass too small for a number.
    _push!(
        "DoubleIntervalCensored Normal far truncation",
        (θ, obs) -> logpdf(Normal(θ[1], θ[2]), 999.0) + sum(
            logpdf(
                double_interval_censored(
                    Normal(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 10.0, interval = 1.0
                ), obs
            )
        ) + logpdf(
            double_interval_censored(
                Normal(θ[1], θ[2]), Uniform(0.0, 1.0); upper = 10.0
            ), 7.0
        ),
        [1000.0, 1.0], (Constant([6.0, 7.0]),)
    )
    # Survival of an interval-censored law far in the upper tail, as a record
    # right-censored late in follow-up scores it.
    _push!(
        "DoubleIntervalCensored Gamma+Uniform logccdf tail",
        (θ, obs) -> sum(
            x -> logccdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1.0
                ), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs_tail),)
    )
    # The same with a truncation bound so far out that the CDF there is one.
    _push!(
        "DoubleIntervalCensored Gamma+Uniform logccdf loose truncation",
        (θ, obs) -> sum(
            x -> logccdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 90.0
                ), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs_tail),)
    )

    # Batched masses on a daily grid with a uniform primary event: the
    # boundary CDFs and survival functions are evaluated together, sharing the
    # delay CDF between adjacent windows. The zero observation puts the first
    # boundary at the support edge.
    obs_grid = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0]
    _push!(
        "DoubleIntervalCensored Gamma+Uniform batched grid",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1.0
                ),
                obs
            )
        ),
        [2.0, 3.0], (Constant(obs_grid),)
    )
    _push!(
        "DoubleIntervalCensored Gamma+Uniform truncated batched grid",
        (θ, obs) -> sum(
            logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 40.0
                ),
                obs
            )
        ),
        [2.0, 3.0], (Constant(obs_grid),)
    )
    _push!(
        "DoubleIntervalCensored Gamma+Uniform batched cdf",
        (θ, xs) -> sum(
            cdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    interval = 1.0, upper = 40.0
                ),
                xs
            )
        ),
        [2.0, 3.0], (Constant(collect(0.0:1.0:30.0)),)
    )

    _push!(
        "IntervalCensored LogNormal regular",
        (θ, obs) -> sum(
            x -> logpdf(interval_censored(LogNormal(θ[1], θ[2]), 1.0), x),
            obs
        ),
        [1.0, 0.75], (Constant(obs_int),)
    )

    # Two data contexts: the observations and the interval boundaries.
    _push!(
        "IntervalCensored Gamma arbitrary",
        (
            θ, obs,
            bnd
        ) -> sum(logpdf(interval_censored(Gamma(θ[1], θ[2]), bnd), obs)),
        [2.0, 1.5], (Constant(obs_int_gamma), Constant(boundaries))
    )

    _push!(
        "DoubleIntervalCensored LogNormal",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                double_interval_censored(
                    LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 10.0, interval = 1.0
                ), x
            ),
            obs
        ),
        [1.0, 0.75], (Constant(obs_double),)
    )

    # Batched (vectorised) `pdf`/`logpdf` over a lag vector. These hit the
    # `pdf(::IntervalCensored, ::AbstractVector)` boundary-cache path that
    # the scalar scenarios never exercise; batched `logpdf` routes
    # through it too. All four cases score over a partial support, not the full
    # `0:9`: `sum(pdf(dic, 0:9))` is identically 1.0, so its gradient is the
    # zero vector and would match the reference even if AD silently zeroed the
    # path. Partial support makes the reference genuinely non-zero. `obs` rides
    # as a `Constant` so the gradient is w.r.t. the delay params only.
    obs_batch = collect(0.0:1.0:5.0)
    obs_double_batch = [1.0, 2.0, 4.0, 6.0]
    _push!(
        "IntervalCensored LogNormal regular batched pdf",
        (θ, obs) -> sum(
            pdf(interval_censored(LogNormal(θ[1], θ[2]), 1.0), obs)
        ),
        [1.0, 0.75], (Constant(obs_batch),)
    )
    _push!(
        "IntervalCensored LogNormal regular batched logpdf",
        (θ, obs) -> sum(
            logpdf(interval_censored(LogNormal(θ[1], θ[2]), 1.0), obs)
        ),
        [1.0, 0.75], (Constant(obs_batch),)
    )
    _push!(
        "DoubleIntervalCensored LogNormal batched pdf",
        (
            θ,
            obs
        ) -> sum(
            pdf(
                double_interval_censored(
                    LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 10.0, interval = 1.0
                ),
                obs
            )
        ),
        [1.0, 0.75], (Constant(obs_batch),)
    )
    _push!(
        "DoubleIntervalCensored LogNormal batched logpdf",
        (
            θ,
            obs
        ) -> sum(
            logpdf(
                double_interval_censored(
                    LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 10.0, interval = 1.0
                ),
                obs
            )
        ),
        [1.0, 0.75], (Constant(obs_double_batch),)
    )

    # CensoringIndicator: a per-record `Bool` selects the censored vs
    # exact contribution. The flags are inactive `Constant` data, not model
    # parameters, so branching on `obs.censored` inside `logpdf` is AD-safe
    # on every backend; this scenario exercises both branches (a mix of
    # `true`/`false` flags) in the same gradient call.
    #
    # Interior observations, not `obs_int` (which starts at 0.0): the
    # `censored = false` branch scores the UNDERLYING LogNormal directly,
    # and a LogNormal has zero density at its support boundary, so pairing
    # `value = 0.0` with `censored = false` gives a `-Inf`/`NaN` gradient in
    # every backend, including the ForwardDiff reference itself.
    obs_indicator = [0.5, 1.5, 2.5, 3.5, 4.5]
    censored_flags = [false, true, false, true, false]
    _push!(
        "CensoringIndicator LogNormal mixed exact/censored",
        (
            θ, obs,
            flags
        ) -> _sum_records(
            (θ, x, c) -> logpdf(
                indicate_censoring(
                    interval_censored(LogNormal(θ[1], θ[2]), 1.0)
                ),
                (value = x, censored = c)
            ),
            θ, obs, flags
        ),
        [1.0, 0.75], (Constant(obs_indicator), Constant(censored_flags))
    )

    # PrimaryCensored with a NON-Uniform primary event: a truncated Normal
    # whose mean is a differentiable parameter (θ[3]). No
    # closed form exists for a truncated primary, so this runs
    # the numeric quadrature integrand with a differentiable primary param.
    _push!(
        "PrimaryCensored LogNormal+truncNormal numerical",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                primary_censored(
                    LogNormal(θ[1], θ[2]),
                    truncated_ad_safe(Normal(θ[3], 0.3), 0.0, 1.0)
                ), x
            ),
            obs
        ),
        [1.0, 0.75, 0.5], (Constant(obs),)
    )

    # DoubleIntervalCensored with a Gamma delay (only LogNormal covered).
    _push!(
        "DoubleIntervalCensored Gamma",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                double_interval_censored(
                    Gamma(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 10.0, interval = 1.0
                ), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs_double),)
    )

    # DoubleIntervalCensored with a Weibull delay.
    _push!(
        "DoubleIntervalCensored Weibull",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                double_interval_censored(
                    Weibull(θ[1], θ[2]), Uniform(0.0, 1.0);
                    upper = 10.0, interval = 1.0
                ), x
            ),
            obs
        ),
        [2.0, 1.5], (Constant(obs_double),)
    )

    # Survival path `logccdf` of PrimaryCensored (LogNormal). Interior
    # observations only: `logccdf` has constant-return branches at the
    # support boundaries (returns 0.0 / -Inf), which would zero the
    # gradient and break the reference comparison.
    obs_ccdf = [1.0, 2.0, 3.0, 4.0]
    _push!(
        "PrimaryCensored LogNormal+Uniform logccdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logccdf(
                primary_censored(LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0)),
                x
            ),
            obs
        ),
        [1.0, 0.75], (Constant(obs_ccdf),)
    )

    # Days in one call, which share the ends of their windows.
    for (name, family, θ0) in (
            ("Gamma", Gamma, [2.0, 1.5]), ("LogNormal", LogNormal, [1.0, 0.75]),
            ("Weibull", Weibull, [1.5, 3.0]),
        )
        _push!(
            "PrimaryCensored $name+Uniform cdf and survival of a vector",
            (θ, obs) -> begin
                d = primary_censored(family(θ[1], θ[2]), Uniform(0.0, 1.0))
                return sum(logcdf(d, obs)) + 2 * sum(cdf(d, obs)) +
                    sum(ccdf(d, obs)) + 3 * sum(logccdf(d, obs))
            end,
            θ0, (Constant(collect(1.0:12.0)),)
        )
    end

    # IntervalCensored with regular intervals for Gamma and Weibull (only
    # LogNormal covered).
    _push!(
        "IntervalCensored Gamma regular",
        (θ, obs) -> sum(
            x -> logpdf(interval_censored(Gamma(θ[1], θ[2]), 1.0), x),
            obs
        ),
        [2.0, 1.5], (Constant(obs_int),)
    )
    _push!(
        "IntervalCensored Weibull regular",
        (θ, obs) -> sum(
            x -> logpdf(interval_censored(Weibull(θ[1], θ[2]), 1.0), x),
            obs
        ),
        [2.0, 1.5], (Constant(obs_int),)
    )

    # An explicit solver. A 128-node rule makes the quadrature the dominant
    # cost, so the benchmark follows it. The solver comes from
    # ConvolvedDistributions, which backs `PrimaryCensored` from 0.3; guarded so
    # AirspeedVelocity can still build an older baseline against this PR-tree
    # fixtures module.
    if isdefined(CensoredDistributions, :ConvolvedDistributions)
        # Build the solver inside the closure through a capture-free helper.
        # A captured module breaks the scenario `deepcopy` in
        # DifferentiationInterfaceTest, and a captured solver (holding node
        # arrays) is not provably read-only for Enzyme.
        gl128() = CensoredDistributions.ConvolvedDistributions.AnalyticalSolver(
            CensoredDistributions.ConvolvedDistributions.GaussLegendre(;
                n = 128
            )
        )
        _push!(
            "PrimaryCensored Gamma+truncNormal numerical GaussLegendre solver",
            (
                θ,
                obs
            ) -> sum(
                x -> logpdf(
                    primary_censored(
                        Gamma(θ[1], θ[2]),
                        truncated(Normal(0.5, 0.3), 0.0, 1.0);
                        method = gl128()
                    ),
                    x
                ),
                obs
            ),
            [2.0, 1.5], (Constant(obs),)
        )
    end

    # Latent scalar conditional `logpdf(PrimaryConditional(latent(d), p), y)`:
    # the deterministic `PrimaryConditional(d, p)` path (AD-safe, no
    # quadrature). Gradient flows w.r.t. the delay params; the primaries ride as
    # inactive `Constant`. Guarded on `latent` so the AirspeedVelocity baseline
    # skips it.
    if isdefined(CensoredDistributions, :latent)
        primaries = [0.2, 0.5, 0.3, 0.7, 0.4]
        _push!(
            "Latent PrimaryConditional LogNormal scalar logpdf",
            (
                θ, obs,
                prim
            ) -> _sum_records(
                (θ, x, p) -> logpdf(
                    PrimaryConditional(
                        latent(
                            primary_censored(
                                LogNormal(θ[1], θ[2]),
                                Uniform(0.0, 1.0)
                            )
                        ), p
                    ), x
                ),
                θ, obs, prim
            ),
            [1.0, 0.75], (Constant(obs), Constant(primaries))
        )

        # Interval-of-latent conditional: scored with a passed primary through
        # `_SecondaryConditional` (interval + truncation, secondary >= primary).
        # Gradient w.r.t. the delay params flows via the interval-mass cdf and
        # Z.
        dic_obs = [2.0, 3.0, 4.0, 5.0, 6.0]
        _push!(
            "Latent double_interval_censored LogNormal scalar logpdf",
            (
                θ, obs,
                prim
            ) -> _sum_records(
                (θ, x, p) -> logpdf(
                    PrimaryConditional(
                        latent(
                            double_interval_censored(
                                LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                                upper = 10.0,
                                interval = 1.0
                            )
                        ), p
                    ), x
                ),
                θ, obs, prim
            ),
            [1.0, 0.75], (Constant(dic_obs), Constant(primaries))
        )

        # Zero-delay interval-of-latent conditional: an obs floored to zero puts
        # the interval's lower edge at the delay's support boundary, where a
        # naive `cdf(LogNormal, 0)` has a `0 * Inf = NaN` derivative. Regresses
        # that the value and delay-parameter gradient stay finite on every
        # backend.
        zero_obs = [0.0, 0.0, 0.0, 1.0, 2.0]
        zero_prim = [0.2, 0.4, 0.6, 0.3, 0.5]
        _push!(
            "Latent double_interval_censored LogNormal zero-delay logpdf",
            (
                θ, obs,
                prim
            ) -> _sum_records(
                (θ, x, p) -> logpdf(
                    PrimaryConditional(
                        latent(
                            double_interval_censored(
                                LogNormal(θ[1], θ[2]), Uniform(0.0, 3.0);
                                upper = 10.0,
                                interval = 1.0
                            )
                        ), p
                    ), x
                ),
                θ, obs, prim
            ),
            [1.0, 0.75], (Constant(zero_obs), Constant(zero_prim))
        )

        # Batched interval-of-latent conditional: the vectorised
        # `logpdf(PrimaryConditional(latent(d), ps), ys)`. Gradient w.r.t. the
        # delay params and the whole primary vector; a zero-delay record keeps
        # the guard.
        batch_obs = [0.0, 1.0, 2.0, 0.0, 5.0, 3.0]
        _push!(
            "Latent double_interval_censored LogNormal batched logpdf",
            (
                θ,
                obs
            ) -> logpdf(
                PrimaryConditional(
                    latent(
                        double_interval_censored(
                            LogNormal(θ[1], θ[2]), Uniform(0.0, 3.0);
                            upper = 10.0,
                            interval = 1.0
                        )
                    ), θ[3:end]
                ), obs
            ),
            vcat(1.0, 0.75, [0.2, 0.4, 0.6, 0.9, 0.5, 0.3]),
            (Constant(batch_obs),)
        )

        # Batched multivariate `PrimaryConditional(dists, ps)` over
        # heterogeneous per-record distributions. Gradient w.r.t. the delay
        # params and the per-record primaries. Literal constructors keep Enzyme
        # forward working.
        pc_obs = [0.0, 6.0, 4.0, 0.0]
        _push!(
            "PrimaryConditional batched double_interval_censored LogNormal",
            (
                θ,
                obs
            ) -> logpdf(
                CensoredDistributions.PrimaryConditional(
                    [
                        double_interval_censored(
                            LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                            upper = 8.0,
                            interval = 1.0
                        ),
                        double_interval_censored(
                            LogNormal(θ[1], θ[2]), Uniform(0.0, 3.0);
                            upper = 12.0,
                            interval = 3.0
                        ),
                        double_interval_censored(
                            LogNormal(θ[1], θ[2]), Uniform(0.0, 2.0);
                            upper = 10.0,
                            interval = 2.0
                        ),
                        double_interval_censored(
                            LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                            upper = 8.0,
                            interval = 1.0
                        ),
                    ],
                    θ[3:end]
                ),
                obs
            ),
            vcat(1.0, 0.75, [0.2, 1.5, 0.8, 0.4]), (Constant(pc_obs),)
        )

        # Guard for the batched path above: the same law built by a
        # comprehension over per-record windows, with nonzero observations.
        # Enzyme forward with runtime activity once returned a gradient off by a
        # constant in every direction here while reverse mode was correct; the
        # harness checks prepared and reused calls against ForwardDiff.
        _push!(
            "PrimaryConditional batched LogNormal comprehension",
            (θ, obs) -> logpdf(
                CensoredDistributions.PrimaryConditional(
                    [
                        double_interval_censored(
                            LogNormal(θ[1], θ[2]), Uniform(0.0, w); upper = u,
                            interval = w
                        ) for (w, u) in ((1.0, 8.0), (2.0, 10.0), (3.0, 12.0))
                    ],
                    θ[3:end]
                ),
                obs
            ),
            vcat(0.8, 0.6, [0.3, 1.1, 0.7]), (Constant([2.0, 4.0, 6.0]),)
        )

        # The delay parameters do not enter the prior on the primary events, and
        # a uniform prior is flat, so these events are tilted.
        _push!(
            "PrimaryEvent product prior over primaries",
            (θ) -> logpdf(
                CensoredDistributions.PrimaryEvent(
                    [
                        double_interval_censored(
                            LogNormal(1.5, 0.75),
                            ExponentiallyTilted(0.0, 1.0, 0.8);
                            upper = 8.0,
                            interval = 1.0
                        ),
                        double_interval_censored(
                            LogNormal(1.5, 0.75),
                            ExponentiallyTilted(0.0, 3.0, -0.3);
                            upper = 12.0,
                            interval = 3.0
                        ),
                    ]
                ),
                θ
            ),
            [0.4, 1.7], ()
        )
        _push!(
            "PrimaryEvent prior shared by all primaries",
            (θ) -> logpdf(
                CensoredDistributions.PrimaryEvent(
                    double_interval_censored(
                        LogNormal(1.5, 0.75),
                        ExponentiallyTilted(0.0, 3.0, -0.3);
                        upper = 12.0, interval = 3.0
                    ), 2
                ), θ
            ),
            [0.4, 1.7], ()
        )

        # The weights stop the `cdf` and `ccdf` gradients from cancelling.
        _push!(
            "PrimaryConditional Gamma cdf and survival",
            (θ, y) -> begin
                d = PrimaryConditional(
                    primary_censored(Gamma(θ[1], θ[2]), Uniform(0.0, 1.0)), 0.3
                )
                return 2 * cdf(d, y) + logcdf(d, y) + ccdf(d, y) +
                    logccdf(d, y)
            end,
            [2.0, 1.5], (Constant(3.0),)
        )

        # Records in the upper tail, and mass past the last boundary.
        _push!(
            "PrimaryConditional LogNormal upper tail",
            (θ, y) -> logpdf(
                PrimaryConditional(
                    double_interval_censored(
                        LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1
                    ), [θ[3], θ[4]]
                ), y
            ),
            [1.5, 0.75, 0.3, 0.8], (Constant([12.0, 200.0]),)
        )
        # One record's mass underflows, so each is scored alone.
        _push!(
            "PrimaryConditional Gamma underflowed mass",
            (θ, y) -> logpdf(
                PrimaryConditional(
                    double_interval_censored(
                        Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1
                    ), [θ[3], θ[4]]
                ), y
            ),
            [2.0, 1.0, 0.1, 0.6], (Constant([800.0, 5.0]),)
        )
        _push!(
            "PrimaryConditional Gamma end boundaries",
            (θ, y) -> logpdf(
                PrimaryConditional(
                    interval_censored(
                        primary_censored(
                            Gamma(θ[1], θ[2]), Uniform(0.0, 1.0)
                        ), [0.0, 4.0, 8.0]
                    ), [θ[3], θ[4]]
                ), y
            ),
            [2.0, 1.5, 0.3, 0.8], (Constant([0.0, 8.0]),)
        )

        # A fitted primary time for a record on the first, a middle and the
        # last boundary, alone and together.
        for (label, upper) in (("", nothing), (" truncated", 20.0))
            censor(θ) = interval_censored(
                truncated(
                    primary_censored(
                        LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0)
                    ); upper
                ), [0.0, 4.0, 6.0]
            )
            _push!(
                "PrimaryConditional fitted primary at each boundary" * label,
                (θ, ys) -> begin
                    d = censor(θ)
                    total = logpdf(PrimaryConditional(d, θ[3:5]), ys)
                    for i in eachindex(ys)
                        total += logpdf(PrimaryConditional(d, θ[2 + i]), ys[i])
                    end
                    return total
                end,
                [1.4, 0.5, 0.3, 0.6, 0.8], (Constant([0.0, 4.0, 6.0]),)
            )
        end

        # Gamma delay through batched latent double_interval_censored (exercises
        # `cdf_ad_safe` alongside the shared truncation constant).
        _push!(
            "Latent double_interval_censored Gamma batched logpdf",
            (
                θ,
                obs
            ) -> logpdf(
                PrimaryConditional(
                    latent(
                        double_interval_censored(
                            Gamma(θ[1], θ[2]), Uniform(0.0, 3.0); upper = 10.0,
                            interval = 1.0
                        )
                    ), θ[3:end]
                ), obs
            ),
            vcat(2.0, 1.5, [0.2, 0.4, 0.6, 0.9, 0.5, 0.3]),
            (Constant(batch_obs),)
        )

        # A delay in whole days, some of zero days.
        _push!(
            "Latent double_interval_censored Poisson batched logpdf",
            (θ, obs) -> logpdf(
                PrimaryConditional(
                    double_interval_censored(
                        Poisson(θ[1]), Uniform(0.0, 1.0); upper = 10.0,
                        interval = 1.0
                    ), θ[2:end]
                ), obs
            ),
            [3.0, 0.2, 0.4, 0.6, 0.9, 0.5, 0.3], (Constant(batch_obs),)
        )
    end

    # High-dimensional scenarios. Each observation carries its own delay
    # parameter, so the gradient is taken with respect to many inputs.
    # These give the reverse-mode backends (ReverseDiff, Enzyme reverse,
    # Mooncake reverse) a regime where they win: reverse mode costs one
    # pass regardless of the parameter count, while the forward modes
    # (ForwardDiff, Enzyme forward, Mooncake forward) pay per parameter.
    # Both an analytical and a numerical (quadrature) variant are included:
    # the numerical path does far more work per call, which is where the
    # compiled forward backends (Enzyme, Mooncake) can close the gap on
    # ForwardDiff's Dual-number propagation. Literal constructors keep
    # Enzyme forward working.
    n_hd = 32
    obs_hd = collect(range(0.5, 8.0; length = n_hd))
    _push!(
        "PrimaryCensored LogNormal+Uniform analytical $(n_hd)d",
        (
            θ,
            obs_hd
        ) -> _sum_records(
            (_, m, o) -> logpdf(
                primary_censored(LogNormal(m, 0.5), Uniform(0.0, 1.0)),
                o
            ),
            θ, θ, obs_hd
        ),
        fill(1.0, n_hd), (Constant(obs_hd),)
    )
    _push!(
        "PrimaryCensored LogNormal+Uniform numerical $(n_hd)d",
        (
            θ,
            obs_hd
        ) -> _sum_records(
            (_, m, o) -> logpdf(
                primary_censored(
                    LogNormal(m, 0.5), Uniform(0.0, 1.0);
                    method = CensoredDistributions.NumericSolver()
                ),
                o
            ),
            θ, θ, obs_hd
        ),
        fill(1.0, n_hd), (Constant(obs_hd),)
    )
    _push!(
        "PrimaryCensored Gamma+Uniform analytical $(n_hd)d",
        (
            θ,
            obs_hd
        ) -> _sum_records(
            (_, m, o) -> logpdf(
                primary_censored(Gamma(m, 1.5), Uniform(0.0, 1.0)),
                o
            ),
            θ, θ, obs_hd
        ),
        fill(2.0, n_hd), (Constant(obs_hd),)
    )
    _push!(
        "PrimaryCensored Gamma+Uniform numerical $(n_hd)d",
        (
            θ,
            obs_hd
        ) -> _sum_records(
            (_, m, o) -> logpdf(
                primary_censored(
                    Gamma(m, 1.5), Uniform(0.0, 1.0);
                    method = CensoredDistributions.NumericSolver()
                ),
                o
            ),
            θ, θ, obs_hd
        ),
        fill(2.0, n_hd), (Constant(obs_hd),)
    )

    # Per-record right-truncation bounds: one law per record, scored
    # against its own bound.
    _push!(
        "DoubleIntervalCensored Gamma per-record upper",
        (θ, obs) -> logpdf(
            double_interval_censored(
                Gamma(θ[1], θ[2]), Uniform(0, 1);
                upper = [12.0, 9.0, 10.0], interval = 1.0
            ),
            obs
        ),
        [2.0, 2.0], (Constant([4.0, 6.0, 3.0]),)
    )

    # Interop with ModifiedDistributions laws and ConvolvedDistributions
    # chains as the inner delay. `gate` and `thin` are defective (mass < 1),
    # so these exercise the forwarded `occurrence_probability` at the top of
    # the censored support.
    U = Uniform(0.0, 1.0)
    obs_mod = [1.0, 2.0, 3.0, 4.0]
    _push!(
        "Modified weight PrimaryCensored LogNormal+Uniform",
        (θ, obs) -> sum(
            x -> logpdf(
                primary_censored(weight(LogNormal(θ[1], θ[2]), 2.0), U), x
            ),
            obs
        ),
        [1.0, 0.5], (Constant(obs_mod),)
    )
    _push!(
        "Modified thin DoubleIntervalCensored LogNormal",
        (θ, obs) -> sum(
            x -> logpdf(
                double_interval_censored(
                    thin(LogNormal(θ[1], θ[2]), 0.7), Uniform(0, 1);
                    upper = 10,
                    interval = 1
                ),
                x
            ),
            obs
        ),
        [1.0, 0.5], (Constant(obs_mod),)
    )
    _push!(
        "Modified affine PrimaryCensored LogNormal+Uniform",
        (θ, obs) -> sum(
            x -> logpdf(
                primary_censored(
                    affine(LogNormal(θ[1], 0.5); shift = θ[2], scale = 1.0),
                    U
                ),
                x
            ),
            obs
        ),
        [1.0, 0.5], (Constant(obs_mod),)
    )
    _push!(
        "Modified modify DoubleIntervalCensored LogNormal",
        (θ, obs) -> sum(
            x -> logpdf(
                double_interval_censored(
                    modify(LogNormal(θ[1], θ[2]), 0.5), Uniform(0, 1);
                    interval = 1
                ),
                x
            ),
            obs
        ),
        [1.0, 0.5], (Constant(obs_mod),)
    )
    _push!(
        "Modified gate DoubleIntervalCensored Weibull",
        (θ, obs) -> sum(
            x -> logpdf(
                double_interval_censored(
                    gate(Weibull(θ[1], θ[2]), 1.0, 3.0), Uniform(0, 1);
                    upper = 10,
                    interval = 1
                ),
                x
            ),
            obs
        ),
        # The gate keeps [1, 3), so observations must sit inside it.
        [1.5, 2.0], (Constant([1.0, 2.0]),)
    )
    # A shifted delay whose support starts inside the first interval:
    # the first interval keeps its mass (observation 0).
    _push!(
        "Modified affine IntervalCensored Gamma first interval",
        (θ, obs) -> sum(
            x -> logpdf(
                interval_censored(
                    affine(Gamma(θ[1], θ[2]); shift = 0.5, scale = 1.0), 1.0
                ),
                x
            ),
            obs
        ),
        [2.0, 1.0], (Constant([0.0, 1.0, 3.0]),)
    )
    # The sum over days stops at a day that depends on the parameters.
    _push!(
        "IntervalCensored moments without an upper bound",
        θ -> begin
            d = double_interval_censored(
                Gamma(θ[1], θ[2]), Uniform(0.0, 1.0); interval = 1
            )
            return mean(d) + var(d) / 5 + skewness(d) + kurtosis(d) / 3
        end,
        [2.0, 1.5], ()
    )
    _push!(
        "IntervalCensored moments with a truncation and a fitted width",
        θ -> begin
            d = double_interval_censored(
                LogNormal(θ[1], θ[2]), Uniform(0.0, 1.0);
                upper = 15.0, interval = θ[3]
            )
            return mean(d) + var(d) / 5 + skewness(d) + kurtosis(d) / 3
        end,
        [1.5, 0.6, 0.7], ()
    )
    # A truncation selects on the primary event, and with no interval the
    # moments of the observed time are integrals too.
    _push!(
        "Latent moments of truncated delays",
        θ -> begin
            moments(; kwargs...) = begin
                d = CensoredDistributions.latent(
                    double_interval_censored(
                        Gamma(θ[1], θ[2]), Uniform(0.0, θ[3]); kwargs...
                    )
                )
                return sum((1.0, 2.0) .* mean(d)) + sum((0.5, 0.2) .* var(d))
            end
            return moments(; lower = 2.0, upper = 6.0) +
                moments(; upper = 8.0, interval = 1)
        end,
        [2.0, 1.2, 3.0], ()
    )
    _push!(
        "Truncated PrimaryCensored quantile far in the tail",
        θ -> begin
            far = truncated(
                primary_censored(Gamma(θ[1], θ[2]), Uniform(0.0, 1.0));
                lower = 60.0
            )
            near = truncated(
                primary_censored(Gamma(θ[1], θ[2]), Uniform(0.0, 1.0));
                lower = 1.0, upper = 6.0
            )
            return quantile(far, θ[3]) + quantile(near, θ[3])
        end,
        [2.0, 1.5, 0.4], ()
    )
    _push!(
        "PrimaryCensored mixture quantile",
        θ -> quantile(
            primary_censored(
                MixtureModel(
                    [Gamma(θ[1], 1.0), Gamma(θ[2], 1.5)], [0.4, 0.6]
                ), Uniform(0.0, 1.0)
            ), θ[3]
        ),
        [2.0, 4.0, 0.3], ()
    )
    _push!(
        "Convolved daily delays",
        (θ, obs) -> begin
            daily(scale) = double_interval_censored(
                Gamma(2.0, scale), Uniform(0.0, 1.0); interval = 1
            )
            total = CensoredDistributions.ConvolvedDistributions.convolved(
                daily(θ[1]), daily(θ[2])
            )
            return sum(y -> logpdf(total, y), obs)
        end,
        [1.5, 0.8], (Constant([2.0, 4.0, 9.0]),)
    )
    # Infections counted by day under a hazard that changes daily, as in a
    # trial during an outbreak.
    _push!(
        "Modified daily hazard IntervalCensored Exponential",
        (θ, counts) -> begin
            law = modify(
                Exponential(1.0),
                piecewise_effect(;
                    breaks = 1.0:(length(θ) - 1), multipliers = θ
                ); link = LogLink
            )
            days = 0:(length(θ) - 1)
            return sum(counts .* logpdf(interval_censored(law, 1), days))
        end,
        0.01 .+ 0.009 .* sin.((1:55) ./ 8),
        (Constant([1.0 + (3 * j) % 7 for j in 1:55]),)
    )
    # Chain marginal as ComposedDistributions' `observed_distribution`
    # builds it for a `Sequential` chain.
    _push!(
        "Convolved Gamma+LogNormal chain DoubleIntervalCensored",
        (θ, obs) -> sum(
            x -> logpdf(
                double_interval_censored(
                    CensoredDistributions.ConvolvedDistributions.Convolved(
                        (Gamma(θ[1], 1.0), LogNormal(θ[2], 0.4))
                    ), Uniform(0, 1); upper = 15, interval = 1
                ),
                x
            ),
            obs
        ),
        [2.0, 0.5], (Constant([2.0, 4.0, 6.0]),)
    )
    # The first delay's density has a corner at the end of its window.
    _push!(
        "Convolved PrimaryCensored Exponential+Uniform then LogNormal",
        (θ, obs) -> sum(
            x -> logpdf(
                ConvolvedDistributions.Convolved(
                    (
                        primary_censored(Exponential(θ[1]), U),
                        LogNormal(θ[2], 0.4),
                    )
                ), x
            ),
            obs
        ),
        [2.0, 0.5], (Constant([2.0, 4.0, 6.0]),)
    )
    # Window masses, including the defective upper tail
    # `log(occ - F(lower))`.
    _push!(
        "logmass Gamma+Uniform windows",
        (θ, lo, hi) -> _sum_records(
            (θ, l, h) -> logmass(
                primary_censored(Gamma(θ[1], θ[2]), U), l, h
            ),
            θ, lo, hi
        ),
        [2.0, 1.5], (Constant([1.0, 8.0, 4.0]), Constant([3.0, 9.0, Inf]))
    )
    _push!(
        "logmass gate Weibull+Uniform upper tail",
        (θ, lo) -> sum(
            l -> logmass(
                primary_censored(gate(Weibull(θ[1], θ[2]), 1.0, 3.0), U),
                l, Inf
            ),
            lo
        ),
        [1.5, 2.0], (Constant([0.5, 2.0]),)
    )

    return out
end

end # module
