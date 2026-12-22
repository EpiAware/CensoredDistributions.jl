# Does a compiled ReverseDiff tape give the right gradient away from the point
# it was recorded at?
#
#   TAPE_FAR=1 julia --project=test/ad test/ad/tape_replay.jl [name filter]
#
# TAPE_FAR adds points 10 times smaller and larger. TAPE_RECORDS sets how many
# points a tape is recorded at.
#
# Each scenario in the package's ADFixtures is closed over its constants. A
# tape is recorded and compiled at one point and replayed at the others. A
# replay is STALE when it differs from ForwardDiff at a point where a freshly
# recorded tape agrees with ForwardDiff.
using ADFixtures
loaded(name) = only(m for (k, m) in Base.loaded_modules if k.name == name)
const RD = loaded("ReverseDiff")
const FD = loaded("ForwardDiff")

unwrap(c) = hasproperty(c, :data) ? c.data : c
close(a, b) = all(isfinite, a) && isapprox(a, b; rtol = 1.0e-5, atol = 1.0e-7)

function points(x)
    xs = [float.(x)]
    for d in (0.4, -0.4, 1.2, -1.2, 2.5, -2.5)
        push!(xs, x .+ d)
    end
    far = haskey(ENV, "TAPE_FAR") ? (0.1, 10.0) : ()
    for m in (0.3, 3.0, far...)
        push!(xs, x .* m)
    end
    for i in Iterators.take(eachindex(x), 6), d in (1.5, -1.5, 0.3, -0.3)
        y = float.(copy(x)); y[i] += d; push!(xs, y)
    end
    return xs
end

attempt(f) = try
    f()
catch
    nothing
end

function check(s)
    f = let g = s.f, c = map(unwrap, s.contexts)
        x -> g(x, c...)
    end
    good = []
    fresh_wrong = 0
    for x in points(s.x)
        v = attempt(() -> f(x))
        v isa Real && isfinite(v) || continue
        g = attempt(() -> FD.gradient(f, x))
        g !== nothing && all(isfinite, g) || continue
        r = attempt(() -> RD.gradient(f, x))
        r !== nothing && close(r, g) ? push!(good, (x, g)) : (fresh_wrong += 1)
    end
    stale = []
    threw = 0
    pairs = 0
    # Record at points spread over the list, the first included. A tape can be
    # large, so set TAPE_RECORDS lower if memory runs out.
    k = parse(Int, get(ENV, "TAPE_RECORDS", "8"))
    records = good[unique(round.(Int, range(1, max(1, length(good)); length = min(k, length(good)))))]
    for (a, _) in records
        tape = attempt(() -> RD.compile(RD.GradientTape(f, a)))
        tape === nothing && (threw += 1; continue)
        for (b, g) in good
            pairs += 1
            r = attempt(() -> RD.gradient!(similar(g), tape, b))
            if r === nothing
                threw += 1
            elseif !close(r, g)
                push!(stale, (a, b, r, g))
            end
        end
        tape = nothing
        GC.gc()
    end
    return (; good = length(good), fresh_wrong, pairs, threw, stale)
end

pick = isempty(ARGS) ? "" : ARGS[1]
from = parse(Int, get(ENV, "TAPE_FROM", "1"))
for s in ADFixtures.scenarios()[from:min(end, parse(Int, get(ENV, "TAPE_TO", "100000")))]
    occursin(pick, s.name) || continue
    haskey(ENV, "TAPE_NAMES") && !(s.name in readlines(ENV["TAPE_NAMES"])) && continue
    s.name in split(get(ENV, "TAPE_SKIP", ""), "|") && continue
    r = check(s)
    status = !isempty(r.stale) ? "STALE" : r.pairs <= 1 ? "UNTESTED" : r.threw > 0 ? "THREW" : "ok"
    relative(t) = maximum(abs, t[3] .- t[4]) / max(maximum(abs, t[4]), 1.0e-8)
    worst = isempty(r.stale) ? 0.0 : maximum(t -> isnan(relative(t)) ? Inf : relative(t), r.stale)
    println(join((status, s.name, "points=$(r.good)", "pairs=$(r.pairs)",
        "stale=$(length(r.stale))", "threw=$(r.threw)", "fresh_wrong=$(r.fresh_wrong)", "worst=$(round(worst; sigdigits = 2))"), "\t"))
    if !isempty(r.stale)
        a, b, got, want = r.stale[findmax(t -> isnan(relative(t)) ? Inf : relative(t), r.stale)[2]]
        short(v) = string(round.(collect(Iterators.take(v, 4)); sigdigits = 5))
        println("    recorded at ", short(a), ", replayed at ", short(b), ": ", short(got), ", correct ", short(want))
    end
    flush(stdout)
end
println("FINISHED")
