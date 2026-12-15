# LegacyPrimaryCensored: a verbatim snapshot of the hand-rolled
# primary-censoring implementation that CensoredDistributions 0.3 replaced
# with `ConvolvedDistributions.Convolved` (#928).
# It is the oracle for the parity tests in
# `test/censoring/primarycensored_parity.jl`: the new wrapper must reproduce
# it for every family and grid point there.
# Nothing is exported, so loading it next to CensoredDistributions never
# clashes; the tests reach every name qualified.
module LegacyPrimaryCensored

import Distributions: params, insupport, pdf, logpdf, cdf, logcdf,
    ccdf, logccdf, quantile, mean, var, std, median, sampler
import Base: minimum, maximum

using Distributions: Distributions, Distribution, UnivariateDistribution,
    Continuous, Truncated, Exponential, Gamma, LogNormal, Uniform, Weibull,
    Normal, shape, scale, meanlogx, stdlogx, _in_closed_interval

using Random: AbstractRNG
using LogExpFunctions: logsubexp, log1mexp
using SpecialFunctions: gamma
using EpiAwareADTools: _gamma_cdf, cdf_ad_safe, logcdf_ad_safe
import FastGaussQuadrature
using Optimization: OptimizationFunction, OptimizationProblem, solve, ReturnCode
using OptimizationOptimJL: NelderMead

include("integration.jl")
include("duck_typing.jl")
include("primarycensored_cdf.jl")
include("PrimaryCensored.jl")
include("quantile_optimization.jl")

get_dist(d::PrimaryCensored) = d.dist

end # module LegacyPrimaryCensored
