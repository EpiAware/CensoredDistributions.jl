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
    # - _collect_unique_boundaries: internal boundary builder the AD
    #   extensions mark non-differentiable.
    ei_ignore = (
        :_in_closed_interval,
        :_collect_unique_boundaries,
    ),
    crossref_ignore = (),
    docstring = (;),
    readme = (; path = joinpath(@__DIR__, "..", "..")),
    # docs/pages.jl is package-owned (old layout, Modules group), so it
    # is not regenerated from docs_config.jl.
    docs_pages_in_sync = false,
    extensions = (),
    # The legacy fixture is a frozen copy of the pre-0.3 implementation, kept
    # verbatim as the parity reference, so it is not restyled.
    style = (;
        ignore = [
            "test/fixtures/LegacyPrimaryCensored/src/" * f for f in (
                    "LegacyPrimaryCensored.jl", "PrimaryCensored.jl",
                    "duck_typing.jl", "integration.jl",
                    "primarycensored_cdf.jl", "quantile_optimization.jl",
                )
        ],
    ),
)
