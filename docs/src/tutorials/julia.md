# [Getting Started with Julia](@id julia)

For installing Julia, setting up an editor, working with Julia environments, a
productive REPL, and common setup problems, see
[Using Julia](https://epiaware.org/using-julia) on the EpiAware site.

## Working with CensoredDistributions.jl

### Installing and using the package

```julia-repl
julia> ]
(@v1.12) pkg> add CensoredDistributions
julia> using CensoredDistributions

# Start using the package
julia> using Distributions
julia> primary_censored(Gamma(2, 1), Uniform(0, 1))
```

### Working with the tutorials

The [tutorials](@ref tutorials) are Literate.jl scripts that can be run
directly in the REPL or as standalone Julia scripts.
[Set up](@ref setup) shows how to get the packages they load.

## Next steps

- Work through the [tutorials](@ref tutorials) to learn
  CensoredDistributions.jl.
- Explore the [API documentation](@ref "Public API").
- To contribute, read the [Contributing guide](@ref contributing) and
  [Developer FAQ](@ref developer-faq), which cover the package's `task`
  commands.
