#!/usr/bin/env julia
# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
#
# Run this checkout's benchmark suite and save the results to JSON, via the
# shared EpiAwarePackageTools benchmark harness. The package owns
# `benchmarks.jl` (which defines `SUITE`); this runner is standard.
#
#   julia --project=benchmark benchmark/run.jl [out.json]

using EpiAwarePackageTools.Benchmarks: run_suite, assert_checkout_under_test

out_file = get(ARGS, 1, "results.json")

include(joinpath(@__DIR__, "benchmarks.jl"))  # defines `SUITE`

# Time the checkout, not a registered release the environment resolved.
assert_checkout_under_test(joinpath(@__DIR__, ".."))

run_suite(SUITE; out_file = out_file, seconds = 1, verbose = true)
println("Saved benchmark results to ", out_file)
