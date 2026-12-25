# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Package-specific inputs for the managed `docs/make.jl`.
# See the EpiAwarePackageTools template for every available field.

const TUTORIALS_SUBDIR = "tutorials"
const LIGHT_TUTORIALS = [
    "analytical-primarycensored-cdfs.jl",
    "exponentially-tilted-primary-events.jl",
]
const HEAVY_TUTORIALS = [
    "fitting-with-turing.jl", "covariates-and-groups.jl",
]
const TUTORIAL_ENVIRONMENTS = [
    # Turing and Wren need different versions of FlexiChains.
    "covariates-and-groups.jl" => "environments/wren",
]
const TUTORIAL_STUBS = [
    "fitting-with-turing.md" => "# Fitting CensoredDistributions.jl modified distributions with Turing.jl\n\n## Fitting the same model in latent form",
    "covariates-and-groups.md" => "# [Fitting a delay that varies between people](@id covariates-and-groups)",
]
const HEAVY_BENCHMARKS = ["ad-comparison.jl"]
const BENCHMARK_STUBS = [
    "ad-comparison.md" => "# [AD backend comparison](@id ad-comparison)\n\n## [Choosing a backend](@id ad-backends)",
]
const LINKCHECK_IGNORE = [
    r"censoreddistributions\.epiaware\.org/stable",
]
const DEVELOPMENT_OWNED_PAGES = ["contributing.md"]

# The README shows a pre-rendered image of its example plot. The docs home
# page runs the same code and renders the figure itself, so drop the image.
const INDEX_REWRITES = [
    "![Gamma(2, 3) density beside the double interval censored " *
        "probability mass](docs/src/assets/readme-example.svg)" => "",
]
