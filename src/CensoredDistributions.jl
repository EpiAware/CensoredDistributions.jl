module CensoredDistributions

# Non-submodule imports
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS, TYPEDEF, TYPEDFIELDS,
    TYPEDSIGNATURES
using Random: AbstractRNG, default_rng, Xoshiro

# Explicit imports approach for issue #121
# Import functions that we extend (for method extension)
import Distributions: params, insupport, pdf, logpdf, cdf, logcdf,
    ccdf, logccdf, quantile, mean, var, std, median, sampler,
    loglikelihood
# Import from Base for functions we extend that are re-exported by Distributions
import Base: minimum, maximum
# Use explicit using for types, constructors, and utility functions (no method extension)
using Distributions: Distributions, Distribution, UnivariateDistribution,
    Continuous, Multivariate,
    ValueSupport, Discrete, Truncated, truncated,
    product_distribution, Exponential, Gamma, LogNormal, Uniform,
    Weibull, _in_closed_interval

using PrecompileTools: @setup_workload, @compile_workload

using LogExpFunctions: log1mexp

# Shared AD-safety machinery from EpiAwareADTools
# (EpiAware/CensoredDistributions.jl#850): the AD-safe cdf/logcdf hooks, which
# route a `Gamma` through the gamma CDF whose per-backend rules the analytical
# Weibull/Gamma path relies on.
using EpiAwareADTools: cdf_ad_safe, logcdf_ad_safe, ccdf_ad_safe, logccdf_ad_safe

# Shared vocabulary owned by ConvolvedDistributions: the cdf-bracketing
# quantile for duck-typed inputs, and `get_dist`/`get_dist_recursive`, which
# this package extends for its own wrappers and re-exports so
# `using CensoredDistributions` still provides them.
#
# Primary censoring is also a convolution of the primary event and the delay,
# so its evaluation, solver methods and quantile inversion come from
# ConvolvedDistributions (#928, #912, #919).
using ConvolvedDistributions: ConvolvedDistributions, Convolved,
    AbstractSolverMethod, AnalyticalSolver, NumericSolver,
    quantile_by_optimization, cdf_bracket_quantile
import ConvolvedDistributions: get_dist, get_dist_recursive

# Loaded so ConvolvedDistributions' Optimization extension, which supplies
# `quantile_by_optimization`, is always active.
import Optimization, OptimizationOptimJL

# Exported censoring functions
export primary_censored, interval_censored, double_interval_censored

# Re-exported ConvolvedDistributions solver methods for selecting the
# primary-censoring evaluation path
export AnalyticalSolver, NumericSolver

# Exported distributions
export ExponentiallyTilted

# Exported latent representation and its inverse
export latent, marginal

# Exported latent-form observation distributions (primary prior + conditional)
export PrimaryEvent, PrimaryConditional

# Exported utilities
export get_dist, get_dist_recursive, indicate_censoring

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

include("utils/get_dist.jl")
include("utils/CensoringIndicator.jl")

# Public API - functions that are part of public interface but not exported
include("public.jl")

# Precompile workload covering the double_interval_censored pipeline for
# representative delay distributions, toggling the solver method to hit both
# the analytical and numeric primary-censored CDF paths in a single entry
# point. See https://github.com/EpiAware/CensoredDistributions.jl/issues/212.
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
                    d; primary_event = primary, upper = 10.0,
                    interval = 1.0, method = method
                )
                cdf(dic, x)
                logcdf(dic, x)
                pdf(dic, x)
                logpdf(dic, x)
            end
        end
    end
end

end
