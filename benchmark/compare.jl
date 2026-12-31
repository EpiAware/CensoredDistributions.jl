#!/usr/bin/env julia
# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
#
# Compare two benchmark result files and write a Markdown PR comment, via the
# shared EpiAwarePackageTools benchmark harness. Per-(scenario x backend) AD
# rows are folded into a compact matrix using the `"AD gradients"` group
# convention.
#
#   julia --project=benchmark benchmark/compare.jl pr.json base.json out.md
#
# An empty `base.json` means the base revision failed to run: the comment then
# shows the PR results alone. `BENCHMARK_BASE_FAILED` (comma-separated) names
# the benchmark groups whose base failed, for the note at the top.

import EpiAwarePackageTools
using EpiAwarePackageTools.Benchmarks: compare_comment

const BACKEND_ORDER = [
    "ForwardDiff", "ReverseDiff (tape)", "ReverseDiff (compiled)",
    "Mooncake reverse", "Mooncake forward", "Enzyme reverse",
    "Enzyme forward", "Enzyme reverse (runtime)", "Enzyme forward (runtime)",
    "Reactant",
]

pr_file, base_arg, out_file = ARGS[1], ARGS[2], ARGS[3]
base_file = isempty(base_arg) ? nothing : base_arg
base_failed = filter(
    !isempty, strip.(split(get(ENV, "BENCHMARK_BASE_FAILED", ""), ','))
)

# The opt-in regression gate, set by `benchmark_regression_threshold`. With
# it on, the comment names the regressed benchmarks and `regressions.txt`,
# beside the comment, lists them for the workflow's gate step. With it off
# this calls only what older kit releases have.
threshold = let t = get(ENV, "BENCHMARK_REGRESSION_THRESHOLD", "")
    isempty(t) ? nothing : parse(Float64, t)
end

options = (; backend_order = BACKEND_ORDER)
isempty(base_failed) || (options = merge(options, (; base_failed)))
threshold === nothing ||
    (options = merge(options, (; regression_threshold = threshold)))
comment = compare_comment(pr_file, base_file; options...)
if threshold !== nothing
    regressed = EpiAwarePackageTools.Benchmarks.regressions(
        pr_file, base_file, threshold
    )
    entry((n, r)) = string(n, " (", round(r; digits = 3), "x)\n")
    write(
        joinpath(dirname(out_file), "regressions.txt"), join(entry.(regressed))
    )
end
write(out_file, comment)
println("Wrote benchmark comparison to ", out_file)
