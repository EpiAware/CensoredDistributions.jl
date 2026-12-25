tutorial_pages = [
    "Overview" => "tutorials/index.md",
    "Installation" => "tutorials/installation.md",
    "Analytical CDF solutions" => "tutorials/analytical-primarycensored-cdfs.md",
    "Exponentially tilted primary events" => "tutorials/exponentially-tilted-primary-events.md",
    "Fitting with Turing.jl" => "tutorials/fitting-with-turing.md",
    "Covariates and groups" => "tutorials/covariates-and-groups.md",
    "Julia" => "tutorials/julia.md",
    "FAQ" => "tutorials/faq.md",
]

module_pages = [
    "Public API" => "lib/public.md",
    "Internal API" => "lib/internals.md",
]

dev_pages = [
    "Overview" => "developer/index.md",
    "Contributing" => "developer/contributing.md",
    "Developer FAQ" => "developer/faq.md",
    "Release process" => "developer/release-process.md",
]

pages = [
    "Tutorials" => tutorial_pages,
    "Modules" => module_pages,
    "Benchmarks" => [
        "Performance over time" => "benchmarks/over-time.md",
        "AD comparison" => "benchmarks/ad-comparison.md",
    ],
    "Extensions" => [
        "ChainRulesCore" => "extensions/chain-rules-core.md",
        "Enzyme" => "extensions/enzyme.md",
        "Mooncake" => "extensions/mooncake.md",
    ],
    "Development" => dev_pages,
    "Release notes" => "release-notes.md",
]
