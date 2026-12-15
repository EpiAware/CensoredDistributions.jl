# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Package-specific inputs for the managed `docs/make.jl`.
# See the EpiAwarePackageTools template for every available field.

const TUTORIALS_SUBDIR = "tutorials"
const LIGHT_TUTORIALS = [
    "analytical-primarycensored-cdfs.jl",
    "exponentially-tilted-primary-events.jl",
]
const HEAVY_TUTORIALS = ["fitting-with-turing.jl"]
const TUTORIAL_STUBS = [
    "fitting-with-turing.md" => "# Fitting CensoredDistributions.jl modified distributions with Turing.jl",
]
const HEAVY_BENCHMARKS = ["ad-comparison.jl"]
const BENCHMARK_STUBS = [
    "ad-comparison.md" => "# [AD backend comparison](@id ad-comparison)\n\n## [Choosing a backend](@id ad-backends)",
]
const LINKCHECK_IGNORE = [
    r"censoreddistributions\.epiaware\.org/stable",
]
# Docs link CITATION.cff on `dev`; drop once CITATION.cff is on `main`.
const INDEX_REWRITES = [
    "blob/main/CITATION.cff" => "blob/dev/CITATION.cff",
]
const DEVELOPMENT_OWNED_PAGES = ["contributing.md"]
