# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
# Run a single Literate tutorial in its own process with `execute = true`.
#
# Heavy tutorials (live MCMC fits + CairoMakie/PairPlots) accumulate native
# and memory state when run back-to-back inside one long-lived Documenter
# process, which SIGSEGVs the full build. Executing each one here, in a
# fresh subprocess, runs the code once per process so state cannot
# accumulate. Literate embeds the captured outputs as static blocks
# (DocumenterFlavor + execute = true), so Documenter only renders them.
#
# Usage: julia --project=docs docs/run_literate_tutorial.jl <input.jl> <outdir>

using Literate

input = ARGS[1]
outdir = ARGS[2]

# A page's own output is captured into the page, so a warning annotation for
# CI is written to this file by the page and printed here afterwards.
annotations = tempname()
ENV["EPIAWARE_ANNOTATIONS"] = annotations

try
    Literate.markdown(
        input,
        outdir;
        flavor = Literate.DocumenterFlavor(),
        execute = true,
        mdstrings = true,
        credit = false
    )
finally
    isfile(annotations) && print(read(annotations, String))
end
