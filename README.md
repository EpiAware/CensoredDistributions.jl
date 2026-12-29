# CensoredDistributions.jl <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="CensoredDistributions logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://censoreddistributions.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://censoreddistributions.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/CensoredDistributions.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/CensoredDistributions.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/CensoredDistributions.jl) [![AD](https://github.com/EpiAware/CensoredDistributions.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/CensoredDistributions.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![DOI](https://zenodo.org/badge/862539324.svg)](https://doi.org/10.5281/zenodo.18474651) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FCensoredDistributions&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/CensoredDistributions) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FCensoredDistributions&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/CensoredDistributions) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/CensoredDistributions.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/CensoredDistributions.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

Fit delay distributions when event times are only known to within a window and recent cases are still missing.

## Why CensoredDistributions?

- Fitting observed delays as if they were exact biases the estimate, because the initial event is usually known only to within a window and the longest delays are missing wherever observation stopped.
- `double_interval_censored` adds primary event censoring, interval censoring and right truncation to any `Distributions.jl` distribution, in the order that keeps the likelihood correct.
- The result is still a `Distributions.jl` distribution, so it can be fitted anywhere that takes a distribution, by Bayesian inference or maximum likelihood.
- Common delays with a uniform or exponentially tilted primary event use closed-form CDFs, and every other pairing falls back to numerical integration, so any delay and primary event pair works.
- Gradients are tested against ForwardDiff, ReverseDiff, Enzyme and Mooncake in CI, so a censored likelihood can be fitted with gradient-based methods.

## Installation

The examples below also use Distributions, and CairoMakie for the plot.

```julia
using Pkg
Pkg.add(["CensoredDistributions", "Distributions", "CairoMakie"])
```

## Getting started

Wrap a delay distribution with a primary event window, daily intervals and right truncation:

```julia
using CensoredDistributions, Distributions

delay = Gamma(2, 3)
censored = double_interval_censored(
    delay, Uniform(0, 1); upper = 15, interval = 1
)

pdf(censored, 4)    # 0.122, the chance of a delay recorded as 4 days
cdf(censored, 10)   # 0.906, the chance of one recorded as 10 days or fewer
rand(censored, 5)   # five recorded delays, such as [7.0, 11.0, 3.0, 3.0, 5.0]
```

The result is an ordinary `Distributions.jl` distribution.
Here it is beside the delay it wraps:

```julia
using CairoMakie

x = 0:0.01:20
fig = Figure()
ax = Axis(fig[1, 1]; xlabel = "Delay (days)", ylabel = "Density / mass")
lines!(ax, x, pdf.(delay, x); label = "Gamma(2, 3)")
barplot!(ax, (0:14) .+ 0.5, pdf(censored, 0:14);
    gap = 0.1, alpha = 0.5, label = "Double interval censored")
axislegend(ax)
fig
```

![Gamma(2, 3) density beside the double interval censored probability mass](docs/src/assets/readme-example.svg)

The [tutorials](https://censoreddistributions.epiaware.org/stable/tutorials/) cover each step in turn, including fitting to data, and [Set up](https://censoreddistributions.epiaware.org/stable/tutorials/#setup) shows how to get the other packages they load.

## Relationship to Distributions.jl

Both CensoredDistributions.jl and Distributions.jl's built-in `censored()` function handle censoring, but they address different types of uncertainty:

| Aspect | Distributions.jl `censored()` | CensoredDistributions.jl |
|--------|-------------------------------|---------------------------|
| **Type** | Observation censoring | Event timing censoring |
| **Question** | "Can't measure outside bounds?" | "Don't know exactly when it happened?" |
| **Example** | Lab test detection limits | Disease onset within time window |
| **Use case** | Measurement limitations | Epidemiological modelling |

These approaches complement each other - you can apply observation limits to distributions with event timing uncertainty when both types of censoring affect your data.

## Related packages

- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/) builds event trees from chains, branches and competing outcomes, with a censored delay usable as one delay in the tree.
- [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl) provides discrete renewal recurrences and count-series convolutions (`Convolution`, `Recurrence`), accepting regular-grid interval-censored delays from this package via `delay_masses`.
- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/) convolves independent delays into sums, differences and products.
- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/) rescales, weights and hazard-modifies a distribution, and those modifiers wrap a censored distribution the same way they wrap any other.

## Where to learn more

- Want to get started running code?
  Check out the [Getting started tutorials](https://censoreddistributions.epiaware.org/stable/tutorials/).
- Want to understand the API?
  Check out our [API Reference](https://censoreddistributions.epiaware.org/stable/lib/public).
- Want to chat with someone about `CensoredDistributions`?
  Post on our [GitHub Discussions](https://github.com/EpiAware/CensoredDistributions.jl/discussions).
- Want to contribute to `CensoredDistributions`?
  Check out our [Developer Documentation](https://censoreddistributions.epiaware.org/stable/developer/).
- Want to see our code?
  Check out our [GitHub Repository](https://github.com/EpiAware/CensoredDistributions.jl/).

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/CensoredDistributions.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use CensoredDistributions in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/CensoredDistributions.jl).
A version-specific DOI is available at [https://doi.org/10.5281/zenodo.18474651](https://doi.org/10.5281/zenodo.18474651).

## Code of conduct

Please note that the CensoredDistributions project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
