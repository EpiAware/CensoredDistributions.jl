# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# QA configuration values the managed `quality.jl` testset reads.

using CensoredDistributions

const QA_CONFIG = (
    mod = CensoredDistributions,
    jet_env = joinpath(@__DIR__, "..", "jet"),
    aqua = (;),
    # Non-public names the package imports on purpose:
    # - _in_closed_interval: Distributions' bounds-check utility.
    # - _sorted_unique_positions: the order of the interval boundaries, which
    #   the AD extensions mark non-differentiable.
    ei_ignore = (
        :_in_closed_interval,
        :_sorted_unique_positions,
    ),
    crossref_ignore = (),
    docstring = (;),
    readme = (; path = joinpath(@__DIR__, "..", "..")),
    # docs/pages.jl is package-owned (old layout, Modules group), so it
    # is not regenerated from docs_config.jl.
    docs_pages_in_sync = false,
    extensions = (),
)
