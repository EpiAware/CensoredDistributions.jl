# [Developer FAQ](@id developer-faq)

The [contributing guide](@ref contributing) covers setup, the test and docs commands, and style.

## How do I run specific tests?

Filter by file, name or tag with TestItemRunner:

```julia
using TestItemRunner

# One directory
TestItemRunner.run_tests(".";
    filter = ti -> occursin("test/censoring/", ti.filename))

# One item, by name
TestItemRunner.run_tests(".";
    filter = ti -> occursin("quantile", ti.name))
```

Start Julia with `julia --project=test` from the repository root.

## How do I add a test?

Use the `@testitem` macro in a file under `test/`.
`Test` and `CensoredDistributions` are loaded for you:

```julia
@testitem "My new feature" begin
    using Distributions

    @test my_new_function() isa SomeType
end
```

## How do I check a gradient?

Add a scenario to `test/ADFixtures/src/ADFixtures.jl`, then run it on the backends you want:

```bash
julia --project=test/ad test/ad/run_selected.jl --backend enzyme --scenario Gamma
```

## How do I build the docs without running the tutorials?

Run `task docs-fast`, which replaces the slow tutorials with stubs.

## How do I benchmark a change?

Run `task benchmark-compare`, which compares your branch with `main`.
`benchmark/README.md` covers installing the command-line tool and filtering the suite.

## How do I add a closed form for another delay?

The closed forms are in [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/); see the [FAQ](@ref faq).

## My code changes are not picked up

Load [Revise.jl](https://timholy.github.io/Revise.jl/stable/) before the package:

```julia
using Revise
using CensoredDistributions
```

## A dependency will not resolve

Delete the `Manifest.toml` of the environment you are using and instantiate it again.
