#!/usr/bin/env julia
# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
#
# AD gradient test entry, organised as `@testitem`s and run with
# TestItemRunner. The AD items live in their own environment (Enzyme, Mooncake,
# etc. are not main-test deps) and in dedicated per-backend CI.
#
#   julia --project=test/ad test/ad/runtests.jl              # all backends
#   julia --project=test/ad test/ad/runtests.jl enzyme_reverse  # one tag
#
# Per-backend tags let the per-backend CI run a single backend so a transiently
# unstable backend only reds its own badge. With no argument every AD item runs.
#
# A tag that matches nothing is an error, not a pass. The kit adds backends to
# the managed `ad.yaml` matrix over time, but `scenarios.jl` and `ADFixtures`
# are package-owned seeds a sync cannot extend, so a package can end up with a
# CI job for a backend it has no test items for. Left to report green, that job
# also uploads an empty coverage flag behind a public badge.

using TestItemRunner
import EpiAwarePackageTools

# The AD environment is instantiated, so its manifest can be read: fail for an
# org package that only dependencies pin by git.
EpiAwarePackageTools.test_source_pins(
    joinpath(@__DIR__, "..", ".."); envs = ("test/ad",)
)

# With `AD_SHARD=k/n` set (the reusable `ad.yml` sets it when a backend has
# `ad_shards`), this job runs only the kth of n parts of the matched items:
# they are sorted by file then name and dealt in turn. An item that splits its
# own work by `AD_SHARD` (it calls `test_working_backend` or `run_selected`,
# say) runs on every shard instead and takes its share there. Unset, every
# matched item runs. See `EpiAwarePackageTools.ad_shard_filter`.
selected = Symbol.(ARGS)
# An item with no backend tag is in no backend's job, so it runs in the job of
# the first one, as the extension load check does. A backend's own items alone
# decide whether its tag matched.
backend_tags = (
    :forwarddiff,
    :reversediff,
    :reversediff_compiled,
    :enzyme_forward,
    :enzyme_reverse,
    :enzyme_forward_runtime,
    :enzyme_reverse_runtime,
    :mooncake_reverse,
    :mooncake_forward,
    :reactant,
)
first_backend = :forwarddiff
tagged(ti) = any(in(ti.tags), selected)
unclaimed(ti) = first_backend in selected && isdisjoint(ti.tags, backend_tags)
wanted(ti) = isempty(selected) || tagged(ti) || unclaimed(ti)
in_shard = EpiAwarePackageTools.ad_shard_filter(@__DIR__, wanted)

if isempty(ARGS)
    TestItemRunner.run_tests(@__DIR__; filter = in_shard)
else
    # `filter` is called once per discovered item, so it doubles as the
    # matched-anything check without reaching into TestItemRunner internals.
    matched = Ref(false)
    TestItemRunner.run_tests(
        @__DIR__; filter = function (ti)
            tagged(ti) && (matched[] = true)
            return wanted(ti) && in_shard(ti)
        end
    )
    matched[] || error(
        "no AD test item carries any of the requested tags: " *
            join(ARGS, ", ") * ". Add a test item for the backend in " *
            "test/ad/scenarios.jl and the matching entry to " *
            "ADFixtures.backends(), or drop the backend from the ad.yaml " *
            "matrix. An empty run must not report green."
    )
end
