@testitem "delay_masses PMF matches hand-computed masses" begin
    using CensoredDistributions
    using ComposableRecurrences: delay_masses
    using Distributions

    dic = double_interval_censored(
        LogNormal(1.5, 0.75); upper = 10, interval = 1)
    inner = CensoredDistributions.get_dist(dic)
    n = 8

    ref_pmf = [cdf(inner, k + 1) - cdf(inner, k) for k in 0:(n - 1)]
    masses = @inferred delay_masses(dic, n)
    @test length(masses) == n
    @test masses ≈ ref_pmf

    ic = interval_censored(Normal(5, 2), 1)
    @test delay_masses(ic, n) ≈ [pdf(ic, k + 0.5) for k in 0:(n - 1)]
end

@testitem "delay_masses handles non-dyadic float interval widths" begin
    using CensoredDistributions
    using ComposableRecurrences: delay_masses
    using Distributions

    for w in (0.1, 0.7)
        ic = interval_censored(Gamma(2.0, 1.5), w)
        n = 15
        ref_ic = [cdf(Gamma(2.0, 1.5), (k + 1) * w) -
                  cdf(Gamma(2.0, 1.5), k * w)
                  for k in 0:(n - 1)]
        @test delay_masses(ic, n; width = w) ≈ ref_ic
        @test_throws ArgumentError delay_masses(ic, n)

        dic = double_interval_censored(Gamma(2.0, 1.5); interval = w)
        inner = CensoredDistributions.get_dist(dic)
        ref_dic = [cdf(inner, (k + 1) * w) - cdf(inner, k * w)
                   for k in 0:(n - 1)]
        @test delay_masses(dic, n; width = w) ≈ ref_dic
        @test_throws ArgumentError delay_masses(dic, n)
    end
end

@testitem "delay_masses handles weekly (w = 7) censored grids" begin
    using CensoredDistributions
    using ComposableRecurrences: Convolution, Recurrence, delay_masses
    using Distributions

    w = 7
    dic = double_interval_censored(
        LogNormal(2.5, 0.75); upper = 70, interval = w)
    inner = CensoredDistributions.get_dist(dic)
    n = 8
    ref_pmf = [cdf(inner, w * (k + 1)) - cdf(inner, w * k) for k in 0:(n - 1)]

    masses = delay_masses(dic, n; width = w)
    @test masses ≈ ref_pmf
    @test Convolution(dic; lags = n, width = w).kernel ≈ ref_pmf
    @test Recurrence(dic; lags = n, width = w).kernel ≈ ref_pmf[2:end]

    # Default width = 1 mismatches interval = 7 and must be rejected.
    @test_throws ArgumentError delay_masses(dic, n)
    @test_throws ArgumentError Convolution(dic; lags = n)
    @test_throws ArgumentError Recurrence(dic; lags = n)
end

@testitem "Convolution and Recurrence accept IntervalCensored delays" begin
    using CensoredDistributions
    using ComposableRecurrences
    using Distributions

    d1 = double_interval_censored(Gamma(2.0, 1.5); interval = 1)
    d2 = double_interval_censored(LogNormal(1.2, 0.5); interval = 1)
    lags = 6
    series = [2.0, 4.0, 7.0, 3.0, 1.0, 0.0, 5.0]
    pmf1 = ComposableRecurrences.delay_masses(d1, lags)

    conv = Convolution(d1; lags = lags)
    @test conv.kernel ≈ pmf1
    @test conv(series) ≈ Convolution(pmf1)(series)

    rec = Recurrence(d1; lags = lags)
    @test rec.kernel ≈ pmf1[2:end]
    @test rec(series) ≈ Recurrence(pmf1[2:end])(series)

    # Composite wrappers (PerStratum, TimeVarying, Pairwise) take strata-first
    # matrices (S x T) and `Primary()` / `Secondary()` indexing.
    mat = vcat(series', (0.5 .* series)')
    pmf2 = ComposableRecurrences.delay_masses(d2, lags)
    @test Convolution(PerStratum([d1, d2]); lags = lags)(mat) ≈
          Convolution(PerStratum(vcat(pmf1', pmf2')))(mat)
    tv = TimeVarying(fill(d1, length(series)), ComposableRecurrences.Primary())
    @test Convolution(tv; lags = lags)(series) ≈ conv(series)
    @test size(Recurrence(Pairwise([d1 d2; d2 d1]); lags = lags)(mat)) ==
          size(mat)
end

@testitem "delay_masses rejects PrimaryCensored, irregular grids, bad width/lags" begin
    using CensoredDistributions
    using ComposableRecurrences: Convolution, Recurrence, delay_masses
    using Distributions

    pc = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1))
    err_pc = try
        delay_masses(pc, 4)
        nothing
    catch e
        e
    end
    @test err_pc isa ArgumentError
    @test occursin("double_interval_censored", sprint(showerror, err_pc))
    @test_throws ArgumentError Convolution(pc; lags = 4)
    @test_throws ArgumentError Recurrence(pc; lags = 4)

    # double_interval_censored with upper/lower but no interval returns
    # Truncated{<:PrimaryCensored}, which is still continuous and must be
    # rejected rather than falling back to bare continuous handling.
    tpc = double_interval_censored(LogNormal(1.5, 0.75); upper = 10.0)
    err_tpc = try
        delay_masses(tpc, 4)
        nothing
    catch e
        e
    end
    @test err_tpc isa ArgumentError
    @test occursin("double_interval_censored", sprint(showerror, err_tpc))
    @test_throws ArgumentError Convolution(tpc; lags = 4)
    @test_throws ArgumentError Recurrence(tpc; lags = 4)

    ic_arb = interval_censored(Normal(5, 2), [0.0, 1.0, 3.0, 6.0])
    @test_throws ArgumentError delay_masses(ic_arb, 4)
    @test_throws ArgumentError Convolution(ic_arb; lags = 4)

    dic = double_interval_censored(LogNormal(1.5, 0.75); interval = 1)
    @test_throws ArgumentError delay_masses(dic, 4; width = 2)
    @test_throws ArgumentError Convolution(dic; lags = 4, width = 7)
    @test_throws ArgumentError delay_masses(dic, 0)
    @test_throws ArgumentError delay_masses(dic, -2)
end

@testitem "ComposableRecurrences extension introduces zero ambiguities" begin
    using CensoredDistributions
    using ComposableRecurrences
    using Distributions
    using Test

    ext = Base.get_extension(
        CensoredDistributions, :CensoredDistributionsComposableRecurrencesExt)
    @test ext !== nothing
    ambs = Test.detect_ambiguities(
        ext, ComposableRecurrences, CensoredDistributions, Distributions;
        recursive = true)
    ext_ambs = filter(a -> any(m -> m.module == ext, a), ambs)
    @test isempty(ext_ambs)
end
