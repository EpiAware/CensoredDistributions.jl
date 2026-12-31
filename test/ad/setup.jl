# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
#
# AD-harness driver. Wires the shared EpiAwarePackageTools AD harness to the
# package's own AD-fixture registry (`ADFixtures` by convention), then
# exposes `test_working_backend` / `test_partial_backend` / `check_broken`
# as thin locals the scenario test items call. The registry itself (the
# scenarios, backend list, broken/skip bookkeeping) is PACKAGE-OWNED — see
# `test/ad/scenarios.jl` and `test/ADFixtures`; only this wiring is standard.
#
# Force-managed: `update()` overwrites it on every sync. A package whose
# `ADFixtures` registry predates the current `ADRegistry` contract can keep a
# package-owned driver while it migrates via the opt-out marker described in
# `EpiAwarePackageTools.update`'s docstring.

@testsnippet ADHelpers begin
    using ADTypes
    using DifferentiationInterface
    import DifferentiationInterfaceTest as DIT
    using EpiAwarePackageTools
    # The package's AD-fixture registry satisfying the `ADRegistry` contract.
    using ADFixtures
    # Backends the package tests, derived from `_AD_BACKENDS` (the kit's
    # single source of truth for the AD infra) at scaffold time; trim to
    # those the package actually uses.
    using ForwardDiff, ReverseDiff, Enzyme, Mooncake

    const REG = ADFixtures

    # Drive a working backend over the registry's scenarios for a category.
    function test_working_backend(name; category::Symbol = :marginal)
        EpiAwarePackageTools.test_working_backend(
            REG, name;
            scenario_kwargs = (; category = category)
        )
    end

    # Drive a partial backend (every scenario through `check_broken`).
    function test_partial_backend(name)
        EpiAwarePackageTools.test_partial_backend(REG, name)
    end

    # Re-export the shared `check_broken` for any bespoke scenario item.
    const check_broken = EpiAwarePackageTools.check_broken
end

# Every package extension whose trigger packages are in this environment loads.
# A failed extension logs a warning when its triggers load and the package falls
# back to its generic path, which the gradient tests alone can pass, so this
# checks the load itself. It belongs to no backend, so `runtests.jl` runs it in
# the first backend's job.
@testitem "AD extensions load" tags = [:ad, :ad_extensions] begin
    using EpiAwarePackageTools
    using CensoredDistributions
    EpiAwarePackageTools.test_extensions_load(
        CensoredDistributions
    )
end
