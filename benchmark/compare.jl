#!/usr/bin/env julia
# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
#
# Compare two benchmark result files and write a Markdown PR comment, via the
# shared EpiAwarePackageTools benchmark harness. Per-(scenario x backend) AD rows
# are folded into a compact matrix using the `"AD gradients"` group convention.
#
#   julia --project=benchmark benchmark/compare.jl pr.json base.json out.md

import EpiAwarePackageTools
using EpiAwarePackageTools.Benchmarks: compare_comment

const BACKEND_ORDER = [
    "ForwardDiff", "ReverseDiff (tape)", "Mooncake reverse",
    "Mooncake forward", "Enzyme reverse", "Enzyme forward",
    "Enzyme reverse (runtime)", "Enzyme forward (runtime)", "Reactant",
]

pr_file, base_file, out_file = ARGS[1], ARGS[2], ARGS[3]

# The opt-in regression gate, set by `benchmark_regression_threshold`. With
# it on, the comment names the regressed benchmarks and `regressions.txt`,
# beside the comment, lists them for the workflow's gate step. With it off
# this calls only what older kit releases have.
threshold = let t = get(ENV, "BENCHMARK_REGRESSION_THRESHOLD", "")
    isempty(t) ? nothing : parse(Float64, t)
end

if threshold === nothing
    comment = compare_comment(pr_file, base_file; backend_order = BACKEND_ORDER)
else
    comment = compare_comment(
        pr_file, base_file; backend_order = BACKEND_ORDER,
        regression_threshold = threshold
    )
    regressed = EpiAwarePackageTools.Benchmarks.regressions(
        pr_file, base_file, threshold
    )
    write(
        joinpath(dirname(out_file), "regressions.txt"),
        join((string(n, " (", round(r; digits = 3), "x)\n") for (n, r) in regressed))
    )
end
write(out_file, comment)
println("Wrote benchmark comparison to ", out_file)
