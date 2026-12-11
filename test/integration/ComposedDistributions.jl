@testitem "PrimaryCensored and IntervalCensored ComposedDistributions leaf protocol" begin
    using CensoredDistributions
    using ComposedDistributions
    using ComposedDistributions: Context, compose, composed_to_table, free_leaf,
                                 has_uncertain, has_varying, inner_dist,
                                 instantiate, leaf_mean, leaf_var,
                                 node_attributes, rewrap_leaf, shared,
                                 shared_tag, uncertain, uncertain_specs
    using ComposedDistributions.TestUtils: test_leaf_protocol_completeness,
                                           test_node_interface
    using Distributions

    # Official #381 leaf-protocol completeness suite for both wrappers and DIC
    test_leaf_protocol_completeness(
        d -> primary_censored(d, Uniform(0.0, 1.0)); name = "PrimaryCensored")
    test_leaf_protocol_completeness(
        d -> interval_censored(d, 1.0); name = "IntervalCensored")
    test_leaf_protocol_completeness(
        d -> double_interval_censored(d; interval = 1.0, upper = 10.0);
        name = "DoubleIntervalCensored")

    # Single-layer peel (inner_dist) and nested rewrap preservation
    dic = double_interval_censored(
        uncertain(LogNormal(1.5, 0.5); mu = Normal(1.5, 0.5));
        primary_event = Uniform(0.0, 2.0), interval = 1.0, upper = 12.0)
    @test dic isa ComposedDistributions.Uncertain
    @test inner_dist(dic) isa CensoredDistributions.IntervalCensored
    @test free_leaf(dic) == LogNormal(1.5, 0.5)
    @test uncertain_specs(dic) == (; mu = Normal(1.5, 0.5))
    @test has_uncertain(dic)

    rebuilt = rewrap_leaf(dic, LogNormal(2.0, 0.3))
    @test rebuilt isa CensoredDistributions.IntervalCensored
    @test free_leaf(rebuilt) == LogNormal(2.0, 0.3)
    @test rebuilt.dist isa Distributions.Truncated
    @test rebuilt.dist.untruncated isa CensoredDistributions.PrimaryCensored
    @test rebuilt.dist.untruncated.primary_event == Uniform(0.0, 2.0)

    # Full composed_to_table <-> compose(table) round-trip with DIC + uncertain
    tree = compose((onset = dic,
        report = interval_censored(
            shared(:rep, Gamma(2.0, 1.0)), [0.0, 1.0, 3.0, 7.0])))
    tbl = composed_to_table(tree)
    @test any((tbl.role .=== :param) .&& (tbl.param .=== :mu) .&&
              .!isnothing.(tbl.prior))
    @test any(tbl.role .=== :attribute .&& tbl.param .=== :primary_event)
    @test any(tbl.role .=== :attribute .&& tbl.param .=== :boundaries)
    tree_rt = compose(tbl)
    @test composed_to_table(tree_rt).edge == tbl.edge
    @test composed_to_table(tree_rt).value == tbl.value

    # Flat codec parity (unflatten / reconstruct preserves censoring structure)
    @test ComposedDistributions.flat_dimension(tree) == 1
    tree_concrete = ComposedDistributions.reconstruct(tree, [1.8])
    @test !has_uncertain(tree_concrete)
    @test free_leaf(first(ComposedDistributions.node_children(tree_concrete))) ==
          LogNormal(1.8, 0.5)

    # Shared + uncertain tie deduplicates across branches
    tied = interval_censored(
        shared(:rep_u, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.5))),
        1.0)
    tied_tree = compose((onset = dic, r1 = tied,
        r2 = interval_censored(
            shared(:rep_u, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.5))),
            2.0)))
    @test ComposedDistributions.flat_dimension(tied_tree) == 2

    # Covariate-varying leaves propagate cleanly through both wrappers
    vleaf = ComposedDistributions.varying(
        t -> Gamma(2.0, 1.0 + 0.1t); covariate = :day)
    vtree = compose((onset = double_interval_censored(vleaf; interval = 1),))
    @test has_varying(vtree)
    inst = instantiate(vtree, Context(day = 3.0))
    @test !has_varying(inst)
    @test free_leaf(first(ComposedDistributions.node_children(inst))) ==
          Gamma(2.0, 1.3)

    # Reject uncertain/varying/shared primary_event cleanly
    bad_u = primary_censored(
        Gamma(2.0, 1.0), uncertain(Uniform(0.0, 1.0); b = Uniform(0.5, 2.0)))
    @test_throws ArgumentError free_leaf(bad_u)
    @test_throws ArgumentError node_attributes(bad_u)
    bad_v = primary_censored(Gamma(2.0, 1.0), vleaf)
    @test_throws ArgumentError has_varying(bad_v)

    # leaf_mean / leaf_var preserve wrapper moments + show stays inline
    pc_trunc = primary_censored(
        truncated(Normal(0.0, 1.0); lower = 0.0), Uniform(0.0, 2.0))
    @test leaf_mean(pc_trunc) ≈
          mean(truncated(Normal(0.0, 1.0); lower = 0.0)) +
          mean(Uniform(0.0, 2.0))
    @test leaf_var(pc_trunc) ≈
          var(truncated(Normal(0.0, 1.0); lower = 0.0)) +
          var(Uniform(0.0, 2.0))
    @test node_attributes(interval_censored(Gamma(2.0, 1.0), 1.0)) ==
          (; boundaries = 1.0)
    inspect_str = sprint(ComposedDistributions.inspect, tree_concrete)
    @test occursin("LogNormal", inspect_str)
    @test occursin("Gamma", inspect_str)

    # CD#893 end-to-end conformance with Distributions.Censored & Truncated
    c_leaf = censored(LogNormal(1.5, 0.75); upper = 10.0)
    t_leaf = truncated(Gamma(2.0, 1.5); lower = 0.5)
    ic_t = interval_censored(t_leaf, 1.0)
    pc_c = primary_censored(c_leaf, Uniform(0.0, 1.0))
    std_tree = compose((c_branch = ic_t, p_branch = pc_c))
    test_node_interface(std_tree; name = "Censored/Truncated tree")
    @test ComposedDistributions.reconstruct(
        compose((c = uncertain(c_leaf; mu = Normal(1.5, 0.5)),
            t = uncertain(t_leaf; alpha = Gamma(2.0, 1.0)))),
        [1.2, 2.5]) isa ComposedDistributions.AbstractComposedDistribution
end
