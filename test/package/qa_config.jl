# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# QA configuration values the managed `quality.jl` testset reads.

using CensoredDistributions

const QA_CONFIG = (
    mod = CensoredDistributions,
    jet_env = joinpath(@__DIR__, "..", "jet"),
    aqua = (;),
    # Non-public names the package imports on purpose:
    # - Censored: Distributions.jl compatibility in get_dist.jl.
    # - _in_closed_interval: Distributions' bounds-check utility.
    # - _gamma_cdf: EpiAwareADTools' AD-safe gamma CDF, called directly so the
    #   per-backend rules keyed on it fire (#850).
    # - _collect_unique_boundaries: internal boundary builder the AD
    #   extensions mark non-differentiable.
    ei_ignore = (
        :Censored, :_in_closed_interval, :_gamma_cdf,
        :_collect_unique_boundaries,
    ),
    crossref_ignore = (),
    docstring = (;),
    readme = (; path = joinpath(@__DIR__, "..", "..")),
    # docs/pages.jl is package-owned (old layout, Modules group), so it
    # is not regenerated from docs_config.jl.
    docs_pages_in_sync = false,
    extensions = (),
)
