# TEMPORARY: local central finite-difference check of the ForwardDiff
# reference for the scenarios below. Remove once the EpiAwarePackageTools
# AD harness gains its optional FD cross-check of the reference, and enable
# that option instead.
@testitem "ForwardDiff reference matches central differences" tags = [
    :ad, :forwarddiff,
] setup = [ADHelpers] begin
    prefixes = (
        "Modified ", "Convolved ", "censored_logmass ", "Latent ",
        "PrimaryConditional ",
        "IntervalCensored Poisson", "IntervalCensored NegativeBinomial",
        "IntervalCensored Binomial", "IntervalCensored truncated Poisson",
        "IntervalCensored Gamma fitted",
        "DoubleIntervalCensored LogNormal one law per record",
        "DoubleIntervalCensored Gamma+Uniform fitted",
        "PrimaryCensored LogNormal+Uniform every parameter",
        "DoubleIntervalCensored Gamma+Uniform every parameter",
    )
    scens = filter(
        s -> any(p -> startswith(s.name, p), prefixes),
        ADFixtures.scenarios(; with_reference = true)
    )
    @test !isempty(scens)
    for scen in scens
        ctx = map(c -> c.data, scen.contexts)
        f = θ -> scen.f(θ, ctx...)
        θ = scen.x
        h = 1.0e-6
        fd = map(eachindex(θ)) do i
            e = zeros(length(θ))
            e[i] = h
            (f(θ .+ e) - f(θ .- e)) / (2h)
        end
        @test scen.res1 ≈ fd rtol = 1.0e-5 atol = 1.0e-7
    end
end
