@testitem "Public censoring accessors" begin
    using Distributions

    ic = interval_censored(Normal(5, 2), 0.5)
    @test CensoredDistributions.is_regular_intervals(ic)
    @test CensoredDistributions.interval_width(ic) == 0.5
    @test CensoredDistributions.boundaries(ic) == 0.5

    bounds = [0, 18, 65, 100]
    ic_arb = interval_censored(Normal(40, 20), bounds)
    @test !CensoredDistributions.is_regular_intervals(ic_arb)
    @test CensoredDistributions.boundaries(ic_arb) == bounds

    pe = Uniform(0, 1)
    pc = primary_censored(LogNormal(1.5, 0.75), pe)
    @test CensoredDistributions.get_primary_event(pc) === pe
    @test CensoredDistributions.solver_method(pc) isa
        CensoredDistributions.AbstractSolverMethod
    pc_num = primary_censored(LogNormal(1.5, 0.75), pe; method = NumericSolver())
    @test CensoredDistributions.solver_method(pc_num) isa NumericSolver

    for f in (
            :interval_width, :is_regular_intervals, :boundaries,
            :get_primary_event, :solver_method,
        )
        @test Base.ispublic(CensoredDistributions, f)
    end
end
