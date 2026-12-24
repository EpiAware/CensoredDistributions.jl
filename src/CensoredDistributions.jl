@doc raw"""
CensoredDistributions: censored and truncated delay distributions for
epidemiological data.

Builds the observed-delay distribution from a delay distribution by primary
event censoring ([`primary_censored`](@ref)), secondary interval censoring
([`interval_censored`](@ref)) and right truncation, combined in
[`double_interval_censored`](@ref). Every censored law supports the standard
Distributions.jl methods (`pdf`, `cdf`, `logpdf`, `quantile`, `rand`) and
automatic differentiation, so it can be fitted directly with Turing.jl or any
DifferentiationInterface backend.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = double_interval_censored(
           LogNormal(1.5, 0.75), Uniform(0, 1); upper = 10, interval = 1);

julia> round(pdf(d, 3.0); digits = 4)  # mass of the day starting at 3
0.1801
```
"""
module CensoredDistributions

# Non-submodule imports
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS, TYPEDEF,
    TYPEDFIELDS, TYPEDSIGNATURES
using Random: AbstractRNG, default_rng, randexp, Xoshiro

# Import functions that we extend (for method extension)
import Distributions: params, insupport, pdf, logpdf, cdf, logcdf,
    ccdf, logccdf, quantile, mean, var, std, median, sampler,
    loglikelihood, truncated
# Import from Base for functions we extend that are re-exported by Distributions
import Base: minimum, maximum
# Use explicit using for types, constructors, and utility functions (no method
# extension)
using Distributions: Distributions, Distribution, UnivariateDistribution,
    Continuous, Multivariate,
    ValueSupport, Discrete, DiscreteUnivariateDistribution, Truncated,
    Product,
    product_distribution, Exponential, Gamma, LogNormal, Uniform, Normal,
    Erlang, Chisq, LogLogistic, Beta,
    Weibull, UnivariateMixture, component, components, probs,
    _in_closed_interval

using PrecompileTools: @setup_workload, @compile_workload

using LogExpFunctions: logaddexp, logsubexp

# Shared AD-safety machinery from EpiAwareADTools: the AD-safe cdf/logcdf hooks,
# which route a `Gamma` through the gamma CDF whose per-backend rules the
# analytical Weibull/Gamma path relies on.
using EpiAwareADTools: EpiAwareADTools, cdf_ad_safe, logcdf_ad_safe,
    ccdf_ad_safe, logccdf_ad_safe, forward_differentiated, map_params, primal

# Shared vocabulary owned by ConvolvedDistributions: the cdf-bracketing
# quantile for duck-typed inputs, and `get_dist`/`get_dist_recursive`, which
# this package extends for its own wrappers. Primary censoring is a convolution
# of the primary event and the delay, so its evaluation, solver methods and
# quantile inversion come from ConvolvedDistributions too.
using ConvolvedDistributions: ConvolvedDistributions, Convolved, convolved,
    AbstractSolverMethod, AnalyticalSolver, NumericSolver, GaussLegendre,
    quantile_by_optimisation, cdf_bracket_quantile, tilted_window_cdf,
    tilted_window_pdf, is_default_payload
import ConvolvedDistributions: get_dist, mass, logmass

# Loaded so ConvolvedDistributions' Optimization extension, which supplies
# `quantile_by_optimisation`, is always active.
import Optimization, OptimizationOptimJL

# Exported censoring functions
export primary_censored, interval_censored, double_interval_censored

# Exported distributions
export ExponentiallyTilted

# Exported latent representation and its inverse
export latent, marginal

# Exported latent-form observation distributions (primary prior + conditional)
export PrimaryEvent, PrimaryConditional

# Exported utilities
export get_dist, indicate_censoring

include("docstrings.jl")

include("interface.jl")

include("utils/duck_typing.jl")

include("censoring/PrimaryCensored.jl")
include("censoring/IntervalCensored.jl")
include("censoring/double_interval_censored.jl")

include("censoring/Latent.jl")
include("censoring/PrimaryConditional.jl")
include("censoring/secondary_conditional.jl")
include("censoring/latent_observations.jl")

include("distributions/ExponentiallyTilted.jl")
include("censoring/tilted_primary.jl")
include("censoring/primary_event_on.jl")

include("utils/get_dist.jl")
include("utils/CensoringIndicator.jl")
include("utils/tape_nodes.jl")

# Public API - functions that are part of public interface but not exported
include("public.jl")

# Precompile workload covering the double_interval_censored pipeline for
# representative delay distributions, toggling the solver method to hit both
# the analytical and numeric primary-censored CDF paths in a single entry
# point. Batched scoring, quantiles and draws are the slowest first calls.
@setup_workload begin
    delays = (
        Gamma(2.0, 1.5),
        LogNormal(1.5, 0.75),
        Weibull(2.0, 1.5),
        Exponential(1.5),
    )
    primary = Uniform(0.0, 1.0)
    x = 2.5

    @compile_workload begin
        for d in delays
            for method in (AnalyticalSolver(), NumericSolver())
                dic = double_interval_censored(
                    d, primary; upper = 10.0, interval = 1.0, method = method
                )
                cdf(dic, x)
                logcdf(dic, x)
                pdf(dic, x)
                logpdf(dic, x)
            end
            # The integer bounds, width and days a user is likely to write.
            daily = double_interval_censored(
                d, Uniform(0, 1); upper = 10, interval = 1
            )
            logpdf(daily, [1, 2, 3])
            rand(daily, 2)
        end
        quantile(
            double_interval_censored(
                first(delays), Uniform(0, 1); upper = 10, interval = 1
            ), 0.5
        )
    end
end

end
