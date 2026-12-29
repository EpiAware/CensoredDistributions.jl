#src MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
#src The AD page: a cost report, plus the short backend-choice note that
#src carries the `ad-backends` anchor. Lives under `docs/src/benchmarks/`
#src with its own top-level "Benchmarks" nav group, alongside the
#src performance-over-time page (when the package has one) — not nested
#src inside Tutorials.
#src
#src The page has no support table or how-to-choose narrative. A support
#src table would duplicate the README's per-backend coverage badge row and
#src this page's own per-backend scenario coverage, and generic advice
#src belongs to the ecosystem rather than to any one package. Package pages
#src across the org link to its `@ref ad-backends` anchor, which lives on
#src the "Choosing a backend" section below and must stay there.
#src
#src Where the numbers come from is set by `AD_BENCHMARK_RESULTS`: unset, the
#src page measures every (backend, scenario) pair itself; set, it reads the
#src `"AD gradients"` group of the benchmark run's published results and never
#src measures live, because falling back would reinstate the cost pointing at
#src published numbers exists to avoid. The docs build sets it from the
#src package-owned const of that name in `docs/docs_config.jl`, else from the
#src `benchmarks` branch this package's benchmark run deploys to; CI may also
#src set it directly. Reading, aggregating and reporting gaps in that data is
#src `EpiAwarePackageTools.load_ad_benchmarks`/`ad_benchmark_note`, so it is
#src unit tested in the kit rather than only exercised by a docs build.
#src
#src The page body is re-applied on every update so it stays kit-current;
#src everything package-specific it reports (scenarios, backends,
#src broken/skip declarations) is read at docs-build time from the
#src package-owned `test/ADFixtures` registry, so declare a broken scenario
#src there, never here. If this page cannot execute for this package, park
#src it via `FORCE_STUB_TUTORIALS` in `docs/docs_config.jl` instead of
#src editing it.

md"""
# [AD backend comparison](@id ad-comparison)

What each AD backend costs on CensoredDistributions.jl's shared AD scenario set.
A decision between backends can then be made from numbers rather than the general pattern alone.

Which backends are supported is the per-backend badge row in the [README](https://github.com/EpiAware/CensoredDistributions.jl#readme).
It reports each backend's CI status and its coverage flag from the gradient suite.

## Packages used
"""

md"""
```@raw html
<details><summary>Show setup code</summary>
```
"""

using CensoredDistributions
using ADFixtures
import DifferentiationInterfaceTest as DIT
## DIT 0.11 dropped its Chairmarks dependency; `benchmark_differentiation`
## needs it loaded explicitly to resolve `run_benchmark!`.
using Chairmarks
using DataFramesMeta
using Statistics
using CairoMakie
using AlgebraOfGraphics
## Reads the published benchmark results when this build has them.
## Imported qualified rather than `using`: the kit exports a large
## test/scaffold surface this page has no use for.
import EpiAwarePackageTools

CairoMakie.activate!(type = "png", px_per_unit = 2)
set_theme!(theme_latexfonts(); fontsize = 14)

## A DataFrame is `showable` as `text/html`, and both Literate and
## DocumenterVitepress take that branch first — so returning one from a cell
## drops DataFrames' own styled `<table>` (inline styles, a `Row` index
## column, a column-type row, an `N×M DataFrame` caption) straight into the
## page as raw HTML, outside VitePress's table styling. Wrapping the text in
## a type that is showable ONLY as `text/markdown` makes both writers emit a
## plain pipe table instead, which VitePress renders as a native table.
struct MarkdownOutput
    text::String
end
Base.show(io::IO, ::MIME"text/markdown", t::MarkdownOutput) = print(io, t.text)

## Render `df` as a markdown pipe table: first column left-aligned (the
## label), the rest right-aligned (the numbers). A `|` inside a cell would
## otherwise split it into two columns, so escape it -- registry backend
## names are free text.
_cell(x) = replace(string(x), "|" => "\\|")

function markdown_table(df)
    cols = string.(names(df))
    io = IOBuffer()
    println(io, "| ", join(_cell.(cols), " | "), " |")
    println(io, "|:---|", repeat("---:|", max(length(cols) - 1, 0)))
    for row in eachrow(df)
        println(io, "| ", join((_cell(row[c]) for c in cols), " | "), " |")
    end
    return MarkdownOutput(String(take!(io)))
end

backend_entries = ADFixtures.backends()
scenario_list = ADFixtures.scenarios();
## A package can keep the page cheap by benchmarking a subset: an optional
## `ADFixtures.benchmark_scenario_names()` returns the scenario names to keep,
## and the managed page itself stays unedited. The page then says how many of
## the registry's scenarios it times.
selection_note = ""
if isdefined(ADFixtures, :benchmark_scenario_names)
    keep_names = Set(String.(ADFixtures.benchmark_scenario_names()))
    n_registry = length(scenario_list)
    scenario_list = filter(s -> s.name in keep_names, scenario_list)
    if length(scenario_list) < n_registry
        selection_note = "This page times $(length(scenario_list)) of the " *
            "$(n_registry) scenarios that the gradient tests cover; the " *
            "full list is in [`test/ADFixtures`]" *
            "(https://github.com/EpiAware/CensoredDistributions.jl/tree/main/test/ADFixtures)."
    end
end;

md"""
```@raw html
</details>
```
"""

md"""
## Benchmark

`DifferentiationInterfaceTest.benchmark_differentiation` measures each backend on each timed scenario it supports.
A package may time only a selection of its scenarios, which this page then says, while the gradient tests still cover them all.
Where the package's benchmark suite already measures those pairs, this page renders that run's published results.
Otherwise it measures them itself while the docs build runs.
Combinations declared broken or skipped in the registry are excluded from their backend's rows.
They show up as reduced scenario coverage in the `Scenarios` column below, rather than as timings of gradients that are wrong or crash.
The figures are the prepared per-call cost.
Each is the fastest of the recorded samples, whether this build measured it or read it from the benchmark run.
DifferentiationInterface prepares each backend once, recording a tape for ReverseDiff and compiling a rule for Enzyme and Mooncake.
We time the reused operator, so that one-off preparation is excluded.
Where this build measures them, garbage collection is paused inside each timed sample, so timings exclude it.
Bytes allocated are still reported.
This matches repeated use such as an MCMC run, where preparation is amortised over many gradient calls.
Each backend's time and allocations are then divided by the baseline backend's value on the same scenario.
The baseline (ForwardDiff wherever the registry has it) sits at 1.0 by construction.
Values below 1.0 are faster (or lighter), and values above 1.0 are slower (or heavier).
Timings use short per-measurement budgets so the page stays cheap to build.
Treat small differences as indicative rather than exact.
"""

md"""
```@raw html
<details><summary>Show benchmark code</summary>
```
"""

## Where the numbers come from. The docs build sets `AD_BENCHMARK_RESULTS`
## from the package-owned const of that name in `docs/docs_config.jl`, and CI
## may set it directly. Unset, the page measures live below. Set, the page
## reads the benchmark run's published results and never measures live:
## falling back would mean running the whole AD grid in this one process, the
## cost reusing those numbers avoids.
results_path = get(ENV, "AD_BENCHMARK_RESULTS", "")
published = if isempty(results_path)
    nothing
else
    EpiAwarePackageTools.load_ad_benchmarks(
        results_path, [e.name for e in backend_entries];
        scenarios = [s.name for s in scenario_list]
    )
end

## Measure every (backend, scenario) pair here, one backend at a time, each in
## a fresh Julia process. A compiler abort inside one backend (Enzyme's LLVM
## passes can abort the process) then ends that process only, and the memory
## its compilation held is returned before the next backend starts. The worker
## loads the same registry, so it measures what this page would have measured
## in process.
const BACKEND_WORKER = raw"""
using ADFixtures
import DifferentiationInterfaceTest as DIT
using Chairmarks
using DataFramesMeta
import EpiAwarePackageTools
name, names_file, out_file = ARGS
keep = Set(readlines(names_file))
entry = only(e for e in ADFixtures.backends() if e.name == name)
excluded = EpiAwarePackageTools.ad_excluded_scenarios(ADFixtures, name)
scens = filter(
    s -> s.name in keep && !(s.name in excluded), ADFixtures.scenarios()
)
## Each scenario is written as it goes, with the one about to run named first,
## so a worker that crashes leaves behind which scenario it was on.
##
## Collection is paused inside each timed sample: Enzyme forward can segfault
## when the garbage collector starts mid-call. Bytes are still counted.
Chairmarks.DEFAULTS.gc = false
open(out_file, "w") do io
    mark(scenario) = (println(io, "running\t", scenario); flush(io))
    ## Warm-up: one gradient per scenario before anything is timed. The first
    ## call compiles the objective, which should not count as benchmark time. It
    ## also keeps Julia 1.13 from inferring the objective inside the benchmark
    ## closure, which can run away in the compiler (`append_edges!`) on a large
    ## objective. `DIT.DI` is DifferentiationInterface, which the docs
    ## environment reaches through DifferentiationInterfaceTest.
    for s in scens
        s isa DIT.Scenario{:gradient} || continue
        mark(s.name)
        DIT.DI.gradient(s.f, entry.backend, s.x, s.contexts...)
    end
    for s in scens
        mark(s.name)
        part = DataFrame(
            DIT.benchmark_differentiation(
                [entry.backend], [s];
                logging = false, benchmark_test = false,
                benchmark_seconds = 0.5
            )
        )
        for row in eachrow(part)
            row.operator == :gradient || continue
            println(
                io,
                join(("row", row.scenario.name, row.time, row.bytes), '\t')
            )
        end
        flush(io)
    end
end
"""

## crash-report:start
## A worker that dies on a signal (Enzyme forward can segfault when the garbage
## collector starts mid-call) is a crash. The build goes on without that
## backend: the page says it crashed and CI gets a warning annotation. It is not
## retried. A worker that exits with a Julia error is a bug, and fails the build.
live_failures = Pair{String, String}[]
failure_output = String[]
crashes = NamedTuple{
    (:backend, :reason, :scenario), Tuple{String, String, String},
}[]

## The signal that ended a worker, or `nothing` when it did not crash. An exit
## code of 128 or more is the shell's way of reporting a signal.
function crash_reason(proc)
    proc.termsignal != 0 && return "signal $(proc.termsignal)"
    proc.exitcode >= 128 && return "signal $(proc.exitcode - 128)"
    return nothing
end

## The rows a worker wrote, and the scenario it was on when it stopped.
function read_worker(out_file)
    rows = Tuple{String, Float64, Float64}[]
    current = "the first scenario"
    isfile(out_file) || return rows, current
    for line in eachline(out_file)
        fields = split(line, '\t')
        if fields[1] == "running" && length(fields) == 2
            current = String(fields[2])
        elseif fields[1] == "row" && length(fields) == 4
            push!(
                rows,
                (
                    String(fields[2]), parse(Float64, fields[3]),
                    parse(Float64, fields[4]),
                )
            )
        end
    end
    return rows, current
end

## Record a crash and raise a GitHub warning annotation for it. The page runs in
## a process whose output is captured into the page, so the annotation goes to
## the file the runner prints once the page is done, when it names one.
function report_crash(backend, reason, scenario)
    push!(crashes, (; backend, reason, scenario))
    annotation = "::warning title=AD backend crashed::$backend crashed " *
        "($reason) while measuring $scenario"
    file = get(ENV, "EPIAWARE_ANNOTATIONS", "")
    if isempty(file)
        println(annotation)
    else
        open(io -> println(io, annotation), file, "a")
    end
    return nothing
end

## A failed worker's output from its error onwards, where the exception is, or
## else its last lines.
function output_excerpt(log_file)
    lines = readlines(log_file)
    at = findfirst(startswith("ERROR"), lines)
    at === nothing && return join(last(lines, 20), "\n")
    return join(lines[at:min(at + 29, end)], "\n")
end

## One backend's rows as `(scenario, time in seconds, bytes)`, or `nothing`
## when its process crashed or failed.
function measure_backend(entry, names_file)
    out_file = tempname()
    log_file = tempname()
    ## Colour codes would end up in the build error.
    cmd = `$(Base.julia_cmd()) --color=no --project=$(Base.active_project()) -e $BACKEND_WORKER $(entry.name) $names_file $out_file`
    proc = run(pipeline(ignorestatus(cmd); stdout = log_file, stderr = log_file))
    rows, scenario = read_worker(out_file)
    success(proc) && return rows
    reason = crash_reason(proc)
    output = output_excerpt(log_file)
    if reason === nothing
        reason = "exit code $(proc.exitcode)"
        push!(live_failures, entry.name => reason)
        ## A cell's warnings are captured into the page, so the output goes in
        ## the build error, which reaches the CI log.
        push!(failure_output, "$(entry.name), on $scenario:\n$output")
    else
        @warn "AD backend $(entry.name) crashed ($reason) on $scenario" output
        report_crash(entry.name, reason, scenario)
    end
    return nothing
end

function measure_backends()
    names_file = tempname()
    write(names_file, join((s.name for s in scenario_list), '\n'))
    rows = NamedTuple{
        (:backend, :scenario, :time_us, :bytes_kb), Tuple{String, String, Float64, Float64},
    }[]
    for entry in backend_entries
        measured = measure_backend(entry, names_file)
        measured === nothing && continue
        for (scenario, time, bytes) in measured
            ## Label rows with the registry's backend name, which distinguishes
            ## configurations (e.g. Enzyme forward vs reverse) sharing a package.
            time_us = time * 1.0e6
            bytes_kb = bytes / 1024
            (isfinite(time_us) && isfinite(bytes_kb)) || continue
            push!(rows, (; backend = entry.name, scenario, time_us, bytes_kb))
        end
    end
    isempty(live_failures) || error(
        "AD backends stopped while being measured: ",
        join((string(n, " (", r, ")") for (n, r) in live_failures), ", "),
        ".\n\n", join(failure_output, "\n\n")
    )
    return DataFrame(rows)
end

## The crashed backends in words, for the top of the results. Empty with none.
function crash_note()
    isempty(crashes) && return ""
    lines = [
        "- `$(c.backend)` crashed ($(c.reason)) while measuring " *
            "`$(c.scenario)`."
            for c in crashes
    ]
    return "**A backend crashed while being measured, so its numbers are " *
        "missing.**\n\n" * join(lines, "\n")
end
## crash-report:end

## Both paths land on the same four columns, so everything below is the same
## whichever one ran. The published rows are already keyed by scenario and
## backend and converted to microseconds and kibibytes by the reader.
bench_long = published === nothing ? measure_backends() :
    DataFrame(published.rows)
have_data = nrow(bench_long) > 0

## The baseline every cost is divided by: ForwardDiff (the org standard) when
## it is among the backends with numbers, otherwise the first that has them.
## Chosen from the data rather than the registry so a run missing the
## ForwardDiff numbers still reports the backends it does have, relative to
## one of them, rather than dividing everything by nothing.
function pick_baseline(measured)
    "ForwardDiff" in measured && return "ForwardDiff"
    isempty(measured) && return "ForwardDiff"
    return first(measured)
end
baseline = pick_baseline(unique(bench_long.backend))

function relative_costs(long, baseline)
    ref = @chain long begin
        @rsubset :backend == baseline
        @select :scenario :ref_time = :time_us :ref_bytes = :bytes_kb
    end
    return @chain long begin
        leftjoin(ref, on = :scenario)
        @rsubset !ismissing(:ref_time) && !ismissing(:ref_bytes)
        @rtransform begin
            :rel_time = :time_us / :ref_time
            :rel_bytes = :bytes_kb / :ref_bytes
        end
    end
end

## Guarded rather than run on an empty frame: with no rows there is no column
## for the row-wise transforms to infer types from, and an empty grouping has
## no columns to order by.
rel = if have_data
    relative_costs(bench_long, baseline)
else
    DataFrame(
        backend = String[], scenario = String[], time_us = Float64[],
        bytes_kb = Float64[], rel_time = Float64[], rel_bytes = Float64[]
    )
end;

## Geometric mean over positive values; guards against a zero-allocation
## scenario sending `log` to -Inf.
function geomean(x)
    pos = filter(>(0), x)
    return isempty(pos) ? NaN : exp(mean(log.(pos)))
end

n_total = length(scenario_list)

function summarise(rel, n_total)
    return @chain rel begin
        @by :backend begin
            :rel_time = round(geomean(:rel_time); digits = 2)
            :rel_bytes = round(geomean(:rel_bytes); digits = 2)
            :scenarios = "$(length(:scenario))/$(n_total)"
        end
        @orderby :rel_time
        rename(
            :backend => "Backend",
            :rel_time => "Relative time",
            :rel_bytes => "Relative allocations",
            :scenarios => "Scenarios"
        )
    end
end

## What this build is missing, as prose: empty when it has every backend the
## registry declares, or when it measured them here rather than reading them.
status_note = published === nothing ? crash_note() :
    EpiAwarePackageTools.ad_benchmark_note(published)
## Trailing `;` because this is the last statement of the chunk: without it
## Literate emits the string itself into the page as a stray output block.
no_data_text = "No measurements are available for this build.";

md"""
```@raw html
</details>
```
"""

MarkdownOutput(join(filter(!isempty, [selection_note, status_note]), "\n\n"))

md"""
### Summary

Geometric mean of the relative cost across the scenarios each backend can handle.
`Scenarios` reports coverage, since a partial backend averages only over the scenarios it differentiates.
"""

## A crashed backend keeps a row, so the table shows it rather than leaving it
## out.
function with_crashes(summary)
    isempty(crashes) && return summary
    table = DataFrame([n => string.(summary[!, n]) for n in names(summary)])
    for c in crashes
        push!(table, (c.backend, "crashed ($(c.reason))", "", "0/$(n_total)"))
    end
    return table
end

have_data ? markdown_table(with_crashes(summarise(rel, n_total))) :
    MarkdownOutput(no_data_text)

md"""
### Spread across scenarios

Each box summarises a backend's relative cost across the scenario set.
The scale is logarithmic, so speed-ups and slow-downs are symmetric around the baseline at 1.0.
"""

md"""
```@raw html
<details><summary>Show plotting code</summary>
```
"""

function long_plot_frame(rel)
    return @chain rel begin
        stack(
            [:rel_time, :rel_bytes],
            variable_name = :metric, value_name = :value
        )
        @rsubset isfinite(:value) && :value > 0
        @rtransform begin
            :metric = :metric == "rel_time" ? "Relative time" :
                "Relative allocations"
            :family = first(split(:backend))
            :mode = occursin("reverse", lowercase(:backend)) ? "reverse" :
                "forward"
        end
    end
end

plot_df = if have_data
    long_plot_frame(rel)
else
    DataFrame(
        backend = String[], scenario = String[], metric = String[],
        value = Float64[], family = String[], mode = String[]
    )
end

## Facet order: time then allocations. AlgebraOfGraphics draws the facets.
metric_order = ["Relative time", "Relative allocations"]

## With nothing measured the axes are left off entirely and the figure carries
## the reason instead: an empty log-scale box plot has no boxes to draw and
## would read as a rendering fault rather than as missing numbers.
fig_relative = if have_data
    draw(
        data(plot_df) *
            mapping(
            :backend => "",
            :value => "Cost relative to $baseline",
            col = :metric => sorter(metric_order)
        ) *
            visual(BoxPlot);
        figure = (size = (1200, 500),),
        axis = (yscale = log10, xticklabelrotation = pi / 4),
        facet = (; linkyaxes = :none)
    )
else
    fig = Figure(size = (1200, 500))
    Label(fig[1, 1], no_data_text; tellwidth = false)
    fig
end;

md"""
```@raw html
</details>
```
"""

fig_relative

md"""
### Per scenario

The same data with one point per scenario, so individual outliers show rather than being summarised.
Scenarios are on the vertical axis and relative cost is on the horizontal axis (log scale).
Backends are coloured, and the plot is faceted by metric.
"""

md"""
```@raw html
<details><summary>Show plotting code</summary>
```
"""

## Scenarios run down the vertical axis, so long names stay readable, and the
## figure grows with their number.
scenario_height = max(500, 150 + 20 * length(unique(plot_df.scenario)))

## As above, the axes are skipped entirely when nothing was measured.
fig_scenarios = if have_data
    draw(
        data(plot_df) *
            mapping(
            :value => "Cost relative to $baseline",
            :scenario => "",
            color = :family => "Backend family",
            marker = :mode => "Mode",
            col = :metric => sorter(metric_order)
        ) *
            visual(Scatter, markersize = 11);
        figure = (size = (1400, scenario_height),),
        axis = (xscale = log10, yreversed = true),
        facet = (; linkxaxes = :none)
    )
else
    fig = Figure(size = (1400, scenario_height))
    Label(fig[1, 1], no_data_text; tellwidth = false)
    fig
end;

md"""
```@raw html
</details>
```
"""

fig_scenarios

md"""
`bench_long` holds the absolute per-scenario timings and allocations behind every relative figure above.
`rel` holds the ratios themselves.

## [Choosing a backend](@id ad-backends)

The numbers above are this package's scenarios, but the shape of them is general.
Forward mode (ForwardDiff, Enzyme forward, Mooncake forward) costs one pass per parameter.
It wins when the parameter count is small.
Reverse mode (ReverseDiff, Enzyme reverse, Mooncake reverse) costs one pass per output regardless of the parameter count.
It pays off once this package's quantities sit inside a larger model with many latent parameters.
Turing's [AD guidance](https://turinglang.org/docs/usage/automatic-differentiation/) puts the crossover around 20 parameters.

ForwardDiff is the simplest fast default below that and needs no configuration.
Above it, switch to a reverse-mode backend through the sampler's `adtype`.
For example, use `sample(model, NUTS(; adtype = AutoMooncake()), 1000)`.
The surest choice is to benchmark the backends on your own model.

Where the registry enables Enzyme, the standard rows use plain `Enzyme.Forward` and `Enzyme.Reverse`, with no runtime activity.
Runtime activity defers per-value activity decisions to runtime, which hides activity bugs that users on plain `AutoEnzyme` then hit.
A package that needs it lists the `*_runtime` backend beside the strict one, with the reason in its broken or skip entry.

```julia
using ADTypes, Enzyme
AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
```

Runtime activity is not free.
On paths that do not need it, it can make Enzyme several times slower.
Where one Enzyme configuration is applied to every scenario, the rows for it above are conservative.

When a backend misbehaves, start with ForwardDiff.
It fails with ordinary Julia `MethodError`s that point at the offending call, where Enzyme and Mooncake report at the compiled-IR level.
`test/ad/run_selected.jl` checks a single (backend, scenario) pair without running the full suite.

```
julia --project=test/ad test/ad/run_selected.jl --backend enzyme --scenario AR
```

A combination that is genuinely broken is declared in the `ADFixtures` registry.
Use `backend_broken_scenarios`, or `backend_skip_scenarios` when it cannot run at all.
That excludes it here and marks it `@test_broken` in the gradient tests rather than leaving the suite red.

## Reproducing this page

Every backend on this page is measured in a single run on one machine.
The figures compare with each other, but not with another machine's.
To regenerate locally, run the following.

```
task docs
```

Or, equivalently, run this.

```
julia --project=docs docs/make.jl
```

The build reads the gradient numbers this package's benchmark run deployed to its `benchmarks` branch, under `history/results/`, whenever it can reach them.
Where it cannot, it measures every backend in the docs process.
For a large registry that takes as long as the whole AD test matrix run one job after another.
Point the build at a results file or directory to read a particular run.

```
AD_BENCHMARK_RESULTS=bench-results julia --project=docs docs/make.jl
```

`docs/docs_config.jl`'s `AD_BENCHMARK_RESULTS` sets the same location for every build.
With either set, the page reads those numbers and never measures anything itself.
A build whose results are missing or incomplete says so above rather than quietly measuring them again.

## See also

- `test/ad/` holds the gradient tests as tagged `@testitem`s, validated against a ForwardDiff reference with `DifferentiationInterfaceTest.test_differentiation`.
  Pass a backend tag (e.g. `TAG=enzyme_reverse task test-ad-backend`) to run a single backend, as the per-backend CI does.
- `test/ADFixtures` is the package-owned registry this page renders from.
  Scenarios, backends, and broken/skip declarations all live there.
- The shared harness and the `ADRegistry` contract live in
  [EpiAwarePackageTools.jl](https://github.com/EpiAware/EpiAwarePackageTools.jl).
"""
