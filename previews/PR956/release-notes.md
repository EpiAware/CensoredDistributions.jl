# Release notes

Every release of this package is published as a GitHub release. The most recent are reproduced below, as they were written there.

## v0.2.22

Released 2026-08-03. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.22).

[Diff since v0.2.21](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.21...v0.2.22)

Compat bump for Turing

_Created manually — the automatic TagBot trigger did not fire for this registration (JuliaRegistries/General#161352)._

## v0.2.21

Released 2026-06-21. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.21).

[Diff since v0.2.20](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.20...v0.2.21)
- Fix a type instability from the numerical integrals switcher which should improve AD performance

- Updates GH actions etc.

**Merged pull requests:**
- ci(deps): bump actions/checkout from 4 to 6 (#292) (@dependabot[bot])

- ci(deps): bump codecov/codecov-action from 6 to 7 (#386) (@dependabot[bot])

- chore: auto-increment version to 0.2.21 (#388) (@github-actions[bot])

- chore: strip issue/PR refs and audit @doc raw in source (#389) (@seabbs-bot)

- fix: type-stable solver selection; add method= route, deprecate force_numeric (#367) (#390) (@seabbs-bot)

- feat: name-based shared-distribution tracking (#394) (@seabbs-bot)

- feat(composers): add edge_means/edge_vars per-edge delay moments (#396) (@seabbs-bot)

- fix(rand): discretise composed-tree event times to each leaf's interval (#397) (@seabbs-bot)

- feat: doc-driven ergonomics for composed distributions (#393) (#398) (@seabbs-bot)

- fix(docs): green full Documenter build (keep Enzyme off composer trees) (#399) (@seabbs-bot)

- feat: convolve_distributions(stack, series) renewal layer (#342) (#401) (@seabbs-bot)

- feat: Affine transform node (shift+scale delay leaf) (#402) (@seabbs-bot)

- feat(composers): intervention operator + #344 operator assessment (#404) (@seabbs-bot)

- docs(andv): switch real-time tutorial to the latent formulation (#405) (@seabbs-bot)

- docs: keep the full Documenter build green for ad-backends (#406) (@seabbs-bot)

- docs: rework composer-toolkit and fitting tutorials (#363) (#407) (@seabbs-bot)

- docs(bdbv): rework line-list case study (tooling + honest recovery) (#408) (@seabbs-bot)

- docs: Rt renewal tutorial demonstrating convolve_distributions(stack, series) (#410) (@seabbs-bot)

- Rt rework: branched convolve, thin/cumulative forward transforms, Competing-in-convolve (#414) (@seabbs-bot)

- fix: derive default_prior positivity from the parameter, not variate support (#415) (@seabbs-bot)

- chore: polish Convolved moments and compose table heuristic (#416) (@seabbs-bot)

- fix(flexichains): read Select and shared params back from a chain (#417) (@seabbs-bot)

- fix(convolve): keep series-through-stack renewal method; fix bare-leaf and interval bugs (#418) (@seabbs-bot)

- fix(ext): correct latent observed-edge scoring and predict_events docs (#419) (@seabbs-bot)

- fix(composers): reject Select nested inside composers with clear errors (#420) (@seabbs-bot)

- fix(composers): Competing validation, branch-prob AD, and nested-outcome moments (#421) (@seabbs-bot)

- feat(latent): vectorised latent scoring + Select nestable inside composers (#424) (@seabbs-bot)

- test: exclude sibling worktrees from TestItemRunner discovery (#427) (@seabbs-bot)

- test: fix Windows test discovery (OS path separator) (#428) (@seabbs-bot)

- fix(latent): floor continuous shift to the edge interval (#423) (#429) (@seabbs-bot)

- ci: pin coverage job to Julia lts for reproducible ext coverage (#252) (#432) (@seabbs-bot)

- docs: drop redundant chain_type=VNChain from examples (#248) (#433) (@seabbs-bot)

- fix(IntervalCensored): type batched CDF cache by distribution params (#403) (#434) (@seabbs-bot)

- refactor: API ergonomics — selecting/competing, event accessors, standard moments, update summary, conformance harness (#435) (@seabbs-bot)

- ci: serialise docs gh-pages deploy to prevent race (#281) (#437) (@seabbs-bot)

- build: add [compat] to test and docs environments (#229) (#439) (@seabbs-bot)

- ci(benchmark): legible PR benchmark comment with AD gradients (#290) (#440) (@seabbs-bot)

- fix(Convolved): treat quadrature window bounds as non-differentiable (#314) (#441) (@seabbs-bot)

- docs: render one API index entry per function (#184) (#442) (@seabbs-bot)

- feat(convolve): build-once DelayPMF for vector evaluation (#371) (#445) (@seabbs-bot)

- feat: compose table prob/compete columns build a Competing node (#358) (#446) (@seabbs-bot)

- feat/docs: epinowcast-style hazard nowcasting model + tutorial (#447) (@seabbs-bot)

- docs(andv): sourced real-time truncation + offspring R(t) model (closes #323) (#448) (@seabbs-bot)

- feat: batch latent model entry composed_distribution_model(latent(d), rows/table) (#450) (@seabbs-bot)

- docs(bdbv): add latent formulation + marginal-vs-latent comparison (#452) (@seabbs-bot)

- feat: whole-compose conv-to-last-observed truncation (closes #366) (#454) (@seabbs-bot)

- fix(composers): rand/mean on a single-branch nested censored compose (#436) (#455) (@seabbs-bot)

- test(ad): register Enzyme-reverse broken scenarios (#444, #319) (#456) (@seabbs-bot)

- feat: linear chain trick lowering + SIR ODE composition tutorial (#457) (@seabbs-bot)

- fix: regex-free dotted edge-name parsing so Mooncake reverse compiles on composed trees (#409) (#458) (@seabbs-bot)

- docs: composer-toolkit polish, extending page, params_table display (#438) (#459) (@seabbs-bot)

- feat: NamedTuple outputs for multivariate composed distributions (closes #425) (#460) (@seabbs-bot)

- fix(latent): drop spurious primary censoring on sampled-origin edges; match target models (#453) (#461) (@seabbs-bot)

- fix(docs): restore the docs build (mkpath lib/, de-ref undocumented internals) (#462) (@seabbs-bot)

- feat: publish benchmark history timeline via gh-pages (closes #224) (#463) (@seabbs-bot)

- fix(docs): linear_chain_stages docstring meets DocstringFormat (#457 base fix) (#464) (@seabbs-bot)

- fix(docs): resolve dead @ref links so the VitePress build passes (#467) (@seabbs-bot)

- feat: wire Select into params/prior introspection (closes #377) (#469) (@seabbs-bot)

- feat: SurvivalDistributions.jl families as composable leaves (closes #465) (#470) (@seabbs-bot)

- fix(docs): andv reproduces target (drop incubation double-count) + marginal-vs-latent comparison (#471) (@seabbs-bot)

- docs: Ebola stratified delay example (closes #103) (#472) (@seabbs-bot)

- feat: varying/partially-pooled per-stratum params for composed models (#473) (@seabbs-bot)

- feat: enrich Competing (no-event, racing-hazard, non-terminal trees) (closes #466) (#474) (@seabbs-bot)

- feat: strip prefixes from Turing model parameter names (closes #267) (#475) (@seabbs-bot)

- feat: vectorized weighted-observation PDF in Turing models (closes #134) (#476) (@seabbs-bot)

- docs: pairwise survival transmission (Kenah/transtat) via racing-hazard Competing (closes #468) (#477) (@seabbs-bot)

- feat: non-terminal whole-tree Competing branches (#466 Feature 3) (#478) (@seabbs-bot)

- fix: shared censored leaf scores with its censoring at a tree origin (closes #395) (#480) (@seabbs-bot)

- docs: normalise tutorial structure + nav consistency (review cleanup) (#481) (@seabbs-bot)

- test/fix: resolve latent edge cases #430 + #443 (#482) (@seabbs-bot)

- fix: Enzyme AD for double_interval_censored(Convolved) + heterogeneous EventTree (#444, #319) (#483) (@seabbs-bot)

- refactor: code-review cleanup (var guard, dedup validators, split censored_specialisations) (#484) (@seabbs-bot)

- fix: non-terminal HazardCompeting cross-cause survival weighting (closes #479) (#485) (@seabbs-bot)

- docs: tune tutorial MCMC budgets for faster builds (keep realistic recovery) (#486) (@seabbs-bot)

- fix: AD-safe logccdf for SurvivalDistributions GeneralizedGamma/LogLogistic leaves (#487) (@seabbs-bot)

- refactor: unify composer tree-walk traversal (D1) (#488) (@seabbs-bot)

- docs: demonstrate whole-compose-chain truncation (composer-toolkit) (#489) (@seabbs-bot)

- docs: pairwise-survival refinements (Weibull leaf, Mooncake, composed-model tooling) (#490) (@seabbs-bot)

- feat: Catalyst extension for modular delay-on-SEIR composition (#400/#177/#125) (#491) (@seabbs-bot)

- docs: review fix-pass (stale cross-ref, empty section, clarifications) (#492) (@seabbs-bot)

- docs: pairwise-survival contact hazard as a beta-regression (Kenah form) (#493) (@seabbs-bot)

- fix: non-terminal HazardCompeting rand fidelity (S1) + nested Competing/Select recursion (S2) (code review) (#494) (@seabbs-bot)

- docs: composer-toolkit censoring progression + competing sampling (#363 review) (#495) (@seabbs-bot)

- docs: branching-competing refinements (real Poisson, dic, batch, trim F3) (#363 review) (#496) (@seabbs-bot)

- docs: bdbv tutorial uses package tooling (update/accessors/DataFramesMeta/get_subtree) (#363 review) (#497) (@seabbs-bot)

- feat: latent-wrapped Competing support in the Turing extension (#363 review) (#498) (@seabbs-bot)

- docs: andv tutorial uses package tooling (compose/Select/batch/update/truncate) (#363 review) (#499) (@seabbs-bot)

- docs: scrub internal jargon + marginalisation callout (#363 review) (#500) (@seabbs-bot)

- docs: ebola tutorial uses the composed-distributions interface (#363 review) (#501) (@seabbs-bot)

- docs/fix: small #363 review cleanups (ad-backends, extending wording, benchmark link) (#502) (@seabbs-bot)

- feat: bare-leaf method + Turing-friendly logpdf for grouped composed eval (#363) (#503) (@seabbs-bot)

- feat: truncation/censoring compose over Sequential, Parallel, Select (#363) (#504) (@seabbs-bot)

- fix: register double_interval_censored(Sequential) broken on Enzyme reverse (#363) (#505) (@seabbs-bot)

- fix: Mooncake reverse-mode on nested-Competing composer trees (#507) (@seabbs-bot)

- ci(deps): bump actions/github-script from 7 to 9 (#508) (@dependabot[bot])

- ci(deps): bump actions/upload-artifact from 4 to 7 (#509) (@dependabot[bot])

- ci(deps): bump actions/download-artifact from 4 to 8 (#510) (@dependabot[bot])

- docs: ebola tutorial uses the grouped composed interface (#363 review) (#521) (@seabbs-bot)

- refactor: remove unused ComposerNode AbstractTrees façade (#511) (#522) (@seabbs-bot)

- fix: numerical robustness & AD type-hardening of boundary returns (#514) (#523) (@seabbs-bot)

- fix: Parallel branch of primary-censored Sequential in flat path (#363) (#524) (@seabbs-bot)

- docs: consolidate marginal-vs-latent, standardise spelling, reorder sidebar, polish (#519) (#525) (@seabbs-bot)

- docs: confirm compose contract, matrix orientation, and adjacent-surface scope (#516, #520) (#526) (@seabbs-bot)

- fix: nested Competing scorer honours per-record right-truncation horizon (#517) (#527) (@seabbs-bot)

- fix: fitting-with-turing recovers correctly + uses Mooncake (#363) (#528) (@seabbs-bot)

- fix: allow nested-tree records with obs_time in the flat marginal path (#517) (#529) (@seabbs-bot)

- docs: consistent fitting-vs-scoring terminology (#530) (@seabbs-bot)

- feat: consolidate composer API — update subsumes node-edits, prune/splice, sequential/parallel constructors (#516, #520) (#531) (@seabbs-bot)

- test: AD-scenario coverage for truncation/parser + trim dead Turing smoke tests (#518) (#532) (@seabbs-bot)

- feat: public composer-node extension API + conformance harness (#363 review) (#533) (@seabbs-bot)

- refactor: keep linear_chain_reactions bridge, SEIR+SIR built in the tutorial from the same delays (#363 review) (#534) (@seabbs-bot)

- feat: residual Competing branch prob + rand_outcome/gammalogcdf follow-ups (#363) (#535) (@seabbs-bot)

- feat: δ-bounded right-truncation window (#520) (#536) (@seabbs-bot)

- feat: tie(d, paths...; name) path-based shared-leaf grouping (#363 review) (#538) (@seabbs-bot)

- docs: DocstringFormat-compliant docstrings for new public API (clean test(1)) (#539) (@seabbs-bot)

- refactor: complete force_numeric -&gt; method= cutover (#515) (#540) (@seabbs-bot)

- docs: consolidate tutorial data into data/{study}/ folders (#363 review) (#541) (@seabbs-bot)

- refactor: split oversized composer files into cohesive units + bridges/ (#512) (#547) (@seabbs-bot)

- feat: difference operator Z = X - Y (dual of Convolved) (#548) (#561) (@seabbs-bot)

- docs: multi-state framing of branching-competing (mapping table + caveats) (#544) (#569) (@seabbs-bot)

- docs: fit-marginal demonstrates the marginal==latent equivalence + adds when-to-prefer guidance (#564-#566) (#570) (@seabbs-bot)

- docs: pairwise-survival — use affine, honest absolute estimands, diagnostics (#549-#552) (#575) (@seabbs-bot)

- docs: epinowcast showcases two-delay composed truncation + ascertainment via thinning (#76, #77) (#576) (@seabbs-bot)

- docs: ebola sim-prose + fitting-with-turing prior note (#553, #555) (#586) (@seabbs-bot)

- docs: composer-toolkit table/matrix front-ends, prune renormalisation, Convolved link (#582-#585) (#587) (@seabbs-bot)

- docs: rt-renewal faster build + honest IFR/PPC framing + aligned Rt grid (#577-#581) (#592) (@seabbs-bot)

- docs: ad-backends accurate coverage claim + survival/analytical/exp-tilted polish (#588-#591) (#593) (@seabbs-bot)

- docs: bdbv latent fit via the vectorised latent path (faster) + honest recovery prose (#571-#574) (#594) (@seabbs-bot)

- perf: type-stable latent_primary_priors for fast Mooncake cold-start (#595) (#596) (@seabbs-bot)

- docs: andv — honest R(t) framing, use composed mean, align prose to code (#556-#560) (#597) (@seabbs-bot)

- feat!: rename composer constructors to compete/resolve/choose (separate competing overload) (#543) (#598) (@seabbs-bot)

- feat: nonparametric (piecewise-constant) hazard leaf distribution (#542) (#608) (@seabbs-bot)

- refactor: finish the compete/resolve/choose rename internally + Choose show helpers (#599, #601, #603, #605) (#609) (@seabbs-bot)

- style: strip internal issue/PR refs from code comments and docstrings (#513) (#614) (@seabbs-bot)

- feat: compact composed-distribution show; detailed render via inspect (#615) (#621) (@seabbs-bot)

- docs: compete in the concept page, fix one_of naming, de-duplicate, nav overview (#622) (@seabbs-bot)

- feat: prior overrides via update on the priors table (#617) (#629) (@seabbs-bot)

- feat: batched record-aware rand(d, rows) dual to record_distributions (#625) (#630) (@seabbs-bot)

- feat: latent&lt;-&gt;marginal switch via a wrapper on the composed tree (#619) (#633) (@seabbs-bot)

- feat: modify — hazard-modified distribution (log/identity/logit, quadrature); remove PiecewiseHazard (#542, #616) (#634) (@seabbs-bot)

- feat: build_priors front-door from a composed distribution (#636) (#652) (@seabbs-bot)

- test: verify nested logpdf/cdf, SurvivalDistributions ambiguity, partly-observed marginalisation (#645, #646, #647) (#653) (@seabbs-bot)

- feat: vectorised posterior/prior extraction off a chain (#635) (#660) (@seabbs-bot)

- feat: clear error messages for wrong-shape rand/logpdf on composed stacks (#648) (#661) (@seabbs-bot)

- feat: probs replaces winning_probabilities for the one-of family (#631) (#662) (@seabbs-bot)

- feat: thin as resolve + NoEvent semantics — works in logpdf/rand, not just convolve (#626) (#663) (@seabbs-bot)

- docs: fit-marginal/pairwise/ebola — 3-way, trajectories, row-merge, trim (#620, #613, #618, #627, #628) (#664) (@seabbs-bot)

- docs: operator map + coordinate table on the concept page (#651, #624, #641) (#665) (@seabbs-bot)

- docs: andv Choose-routing + bdbv row-merge + 3-way + trajectories (#623, #618, #620, #613, #627, #628) (#667) (@seabbs-bot)

- docs: rt-renewal + epinowcast — tooling discretisation, trajectories, trim (#610, #613, #627, #628) (#668) (@seabbs-bot)

- feat: every composer constructor accepts Pairs and a positional NamedTuple (#659) (#671) (@seabbs-bot)

- test: harden interface-conformance harness + per-ext ambiguity checks (#666, #654) (#676) (@seabbs-bot)

- test: AD gradient coverage for thin (resolve+NoEvent) + affine/weight/Convolved/Difference (#666-adjacent) (#677) (@seabbs-bot)

- docs: tooling-swap (param_draws/rand-from-object) + render-confirm + divergence audit (#669) (#679) (@seabbs-bot)

**Closed issues:**
- Turing models in package as an extension (#88)

- Add Ebola outbreak delay distribution example with stratified analysis (#103)

- Leverage vectorized PDF methods in Turing models with weighted observations (#134)

- Explore: Public API index lists each method signature separately (#184)

- Distribution comparison table not showing in readme (#188)

- Publish AirspeedVelocity benchmark history timeline via gh-pages (#224)

- Configure Dependabot for docs and test environments (#229)

- Remove manual setting of flexichains and improve use i.e in the README (#248)

- Pin coverage job to a single Julia version so ext coverage attributes reproducibly (#252)

- Use map_parameters to remove prefixes from Turing model (#267)

- Docs deploy race on gh-pages between concurrent builds (#281)

- Turing docs back to ForwardDiff (#283)

- Get AD benchmarks into the benchmark comment and work out how to make it legible... (#290)

- test: ExplicitImports check misses _gamma_cdf_value_and_partials (intermittent CI failure) (#305)

- Enzyme cannot differentiate quantile(::Gamma) in Convolved numeric quadrature window (#314)

- Enzyme cannot differentiate multi-edge EventTree (heterogeneous edge-tuple recursion) (#319)

- Replication mapping: bdbv-linelist-analysis delay model — component-by-component against converged design (#322)

- Replication mapping: andv hantavirus realtime model (excl. R(t)/case-clusters) — per-record-loop pattern + required package additions (#323)

- Unified primary_censored design (canonical spec) (#329)

- Rebuild: core dispatch-based marginal/latent for primary_censored (#330)

- Rebuild PR3a: composers (Sequential/Parallel/Competing) on PLAIN dists + front-end (#331)

- Fix: upper-only right-truncation (NaN-gradient) + bring truncation to main (#332)

- Rebuild PR3b: composer specialisations on censored internals (#333)

- Rebuild PR3c: external censoring wrappers over composers (#334)

- Rebuild PR3d: Turing extension specialisations for composers + censored types (#335)

- Tracking: rebuild the unified primary_censored stack (against #329) (#336)

- convolve_with_vector: convolve a timeseries through a composed dist stack (EpiNow2-style latent layer) (#342)

- Generic node types & operations for ComposedDistributions (interventions, rescalings, branching, transforms) (#344)

- Restore completeness/ascertainment thinning helpers (thin_by_completeness / completeness_probability) (#349)

- predict_events(chain, model) convenience + 'fit-marginal, sample-event-based' how-to (#350)

- Prior introspection for composed dists: required_parameters() -&gt; table for defining priors (#351)

- Convolved: analytic mean/var/std (sum of components) + PMF-weighting fallback (#352)

- Helper: prior-spec -&gt; Turing submodel for a composed dist (completes the prior workflow) (#353)

- Data-selected disjunction node (case selector) over independent sub-dists (#356)

- Tables.jl edge-list prob/compete columns for Competing in compose (#358)

- composed_distribution_model: by-name row matching needs an event-name convention (#362)

- Design: automatic batched/shared evaluation for many records sharing delay params (strata, time-varying delays) under AD (#364)

- Truncation + observed intermediates: implement whole-compose conv-to-last-observed denominator (#366)

- double_interval_censored is type-unstable (Union solver return) at non-constant-folded call sites, poisoning AD pdf loops (#367)

- Parallel: support plain branches sharing an exact continuous origin (do not force primary censoring) (#368)

- Batched composed eval: per-edge / strata grouping (#364 approach 5) (#370)

- Batched composed eval: opt-in grid/PMF build-once mode (#364 approach 3) (#371)

- Competing marginalise path strips AD gradients via float.(probs) (#372)

- Wire Select into the params / prior introspection interface (#377)

- Make the latent formulation ergonomic: Select-holds-Latent + row-driven latent conditioning (#391)

- Lighten chain_to_params: use FlexiChains native access instead of hand-built VarName optics (#392)

- Doc-driven ergonomics: update(template,chain), Tables.jl model input, support-based/brms priors, sub-dist accessors (#393)

- Leverage shared-dist tags for compute reuse in logpdf / rand (#395)

- Explore: a composed Exp/Gamma delay stack as part of an ODE problem (linear chain trick -&gt; ModelingToolkit ODESystem) (#400)

- IntervalCensored vectorised pdf breaks AD: caches CDFs at the eval-point type, not the distribution param type (#403)

- Mooncake reverse fails on composed trees: Base.compile(::Regex) in dotted edge-name handling (#409)

- update(template, chain) posterior-means path errors on latent composer fits (KeyError on per-record latents) (#411)

- Support Select nested inside Sequential/Parallel composers (#413)

- Latent double_interval_censored fit fails to find valid initial parameters (#423)

- Evaluate NamedTuple-valued event representation (learn from JuliaBUGS #459) (#425)

- Bare-leaf latent(double_interval_censored(...)) errors: get_primary_event missing IntervalCensored method (#430)

- rand of single-branch compose((name = chain,)) Parallel-of-one errors on some nested shapes (#436)

- Vectorised latent chain path doesn't floor the shift: diverges from per-record path for interval-censored chain edges (#443)

- Enzyme AD: EnzymeNoShadowError on double_interval_censored(Convolved) gradient scenario (#444)

- Batch latent model entry: composed_distribution_model(latent(d), rows/table) (re-do on new API) (#449)

- Latent vs marginal density divergence: suspected primary-censoring double-count on sampled-origin edges (interpretation bug) (#453)

- Support SurvivalDistributions.jl families as composable delay leaves (and hazard/survival seam for competing risks) (#465)

- Competing-outcome composition: no-event branch, racing-hazard combinator (dual to convolve), non-terminal subtrees (#466)

- Doc: pairwise survival analysis for transmission (Kenah/transtat) via racing-hazard Competing (#468)

- Non-terminal HazardCompeting: weight composer outcome by cross-cause survival (#479)

- Break up oversized composer files; group related concepts into subfolders (#512)

- Code-style cleanup: strip issue refs from comments/docstrings, drop @doc raw, trim narration banners (#513)

- Numerical robustness & AD type-hardening of boundary/sentinel returns (#514)

- Complete the cutover from force_numeric to the method= / SolverMethod API (#515)

- Nested Competing scorer ignores per-record right-truncation horizon (#517)

- Ensure new code is covered by AD scenarios; remove dead/duplicative tests (#518)

- Docs polish from the composability review: consolidate marginal-vs-latent, standardise spelling, reorder sidebar, clean up pairwise tutorial (#519)

- Nonparametric hazard leaf distribution (piecewise-constant / spline hazard) (#542)

- API clarity: distinct constructor for the fixed-probability competing split vs the racing-hazard competing (#543)

- Docs: multi-state-model framing of the composer stack (reframe branching-competing + concept-&gt;primitive table) (#544)

- Support signed/difference convolutions (e.g. serial intervals) (#546)

- Difference operator: distribution of X - Y (dual of Convolved / sum) (#548)

- docs(pairwise): hand-rolled `Anchored` leaf duplicates the exported `affine` primitive (#549)

- docs(pairwise): fit bypasses the package racing-hazard node with a hand-rolled log-sum-exp on a disproven justification (#550)

- docs(pairwise): weak absolute recovery (R_household, infector tree) from missing infectious-period gating, presented as confident (#551)

- docs(pairwise): nits — PowerGeneralizedWeibull AD claim, no MCMC diagnostics, redundant survival prose (#552)

- docs(fitting-with-turing): default priors are centred on the true parameter values (#553)

- docs(ebola): obs_time truncation applied outside interval censoring is non-normalised for short horizons (#554)

- docs(ebola): nits - simulation prose understates primary-event censoring; repeated bare-leaf framing (#555)

- docs(andv): R(t) recovery weaker than prose claims + 15-vs-13 knot mismatch (#556)

- docs(andv): simulation recovery has downward bias on incubation (truth at 97.5% edge) (#557)

- docs(andv): prose describes mechanisms the code does not use (Select per-record selector; R(t) vs fixed week-1 R) (#558)

- docs(andv): fitted-delay section contradicts itself — composed-object leaf computed then discarded, mean hand-built instead (#559)

- docs(andv): minor polish (#560)

- docs(branching-competing): note small-sample MC error in the three-views cross-check (#562)

- docs(branching-competing): scope the multi-state-model reframe (refs #544) (#563)

- docs(fit-marginal): canonical how-to never demonstrates the marginal==latent equivalence it centres on (#564)

- docs(fit-marginal): how-to gives no when-to-prefer-marginal-vs-latent guidance and does not link the page that does (#565)

- docs(fit-marginal): batch of nits (recovery promise never kept, weak recovery assert, no AD-backend note) (#566)

- docs(epinowcast): showcase hazard modification + two-delay composed truncation (#76) (#567)

- docs(epinowcast): nits (line length, day-of-week prior wording) (#568)

- docs(bdbv): latent fit uses a slow per-record loop instead of the vectorised latent path (#571)

- docs(bdbv): Step 2 recovery prose presents a single-seed 95% CrI miss as expected (#572)

- docs(bdbv): marginal-vs-latent section is wordy and repeats the same equivalence claim (#573)

- docs(bdbv): minor polish (#574)

- docs(rt-renewal): prose oversells IFR recovery from a thin death stream (#577)

- docs(rt-renewal): "posterior-predictive" band is a credible band on the mean, omits Poisson noise (#578)

- docs(rt-renewal): Rt block grid misaligned with the true Rt change points; "truth" is a simplification (#579)

- docs(rt-renewal): subprocess build takes ~41 min, contradicting the "build is fast" prose (#580)

- docs(rt-renewal): batched nits (tell-don't-show asides, minor clarity) (#581)

- docs(composer-toolkit): syntax table and body omit the table/matrix front-end columns (prob/compete/chain) (#582)

- docs(composer-toolkit): unexplained :event_1 slot in Competing outputs, and prune example does not show the renormalisation it claims (#583)

- docs(composer-toolkit): Convolved / convolve_distributions not referenced from the canonical composer page (#584)

- docs(composer-toolkit): batched nits — prose lines over 80 chars and one code line (#585)

- docs(ad-backends): scenario-coverage claim contradicts benchmark output; dead benchmark-history link (#588)

- docs(survival-delay-families): quadrature-table noise in output; reconcile survival AD claims with test suite (#589)

- docs(analytical-primarycensored-cdfs): 'errors &lt; 1e-15' understates measured max error (#590)

- docs(exponentially-tilted-primary-events): minor grammar and axis-orientation nits (#591)

- latent_primary_priors: return a concretely-typed vector for fast Mooncake cold-start (#595)

- consistency: Choose-node internal helpers still use old `select` vocabulary (rename incomplete below the public surface) (#599)

- docs(surface): racing-hazard compete has no home in the concept page (only case studies) (#600)

- consistency: Choose excluded from shared show/tree-render helpers (_node_header / _named_children / _is_composer_dist) (#601)

- docs(surface): stale one_of concept-name across docs after the compete/resolve/choose rename (#602)

- consistency: choose constructor missing from sibling See-also web + minor error-message casing mismatch (#603)

- docs(surface): edit-a-tree table and marginal-vs-latent re-explained across multiple pages (consolidate + cross-link) (#604)

- consistency: batch of rename stragglers (_COMPETING_RESERVED const, select() comment, broken select.jl refs, 'a select' test prose) (#605)

- docs(surface): developer index inline FAQ duplicates developer/faq.md (and the Package-not-found block is in both FAQs) (#606)

- docs(surface): nav/learning-path nits — orienting index, case-study grouping, trim long case studies, hazard-leaf home (#607)

- Composed-tree show is far too verbose: make structural the default, detailed an opt-in inspection tool (#615)

- epinowcast tutorial: composed delay is decorative — hazard layer works on a hand-extracted PMF vector, not the composed distribution (#616)

- Prior-override key API is gross: Dict((Symbol("a.b.c"), :shape) =&gt; prior) — want a :thing / DataFramesMeta-style form (#617)

- Switch marginal &lt;-&gt; latent by wrapping, not by a second hand-rolled model (delay_leaves/latent_segments/latent_rows) (#619)

- Add a batched, record-aware rand(d, rows) dual to record_distributions (stop hand-rolling rand loops) (#625)

- Make thin a constructor over resolve + NoEvent so it works outside convolve (#626)

- Rename winning_probabilities -&gt; probs (standard Distributions mixture interface) for the one-of family (#631)

- Posterior/prior extraction off a chain: vectorised, no manual @varname or per-draw update loops (#635)

- Priors front-door: build_priors / param_priors directly from a composed distribution (#636)

- affine: keep it the general scale·X + shift primitive; ensure downstream handles it (+ docs) (#641)

- Verify: logpdf/pdf/cdf on nested composed objects — methods missing? + close the testing gap (#645)

- Verify: method ambiguity composing a SurvivalDistributions GeneralizedGamma leaf (#646)

- Verify the partly-observed-chain marginalisation contract (interval differences) + add tests (#647)

- Better error messages for rand/logpdf on a composed stack called with the wrong argument shape (#648)

- Docs: operator map diagram + coordinate table for ALL operators on the concept page (#651)

- Aqua.test_ambiguities never exercises extensions (Turing/Catalyst/Integrals/SurvivalDistributions) — add per-ext ambiguity checks (#654)

- feat: accept both Pair... and a positional NamedTuple on every composer constructor (#659)

- Harden the public interface-conformance harness: cover every type + the contract dimensions the review surfaced (#666)

## v0.2.20

Released 2026-06-09. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.20).

[Diff since v0.2.19](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.19...v0.2.20)
- Added a convolved distribution that works with primary censoring

- Dropped integrals.jl as a core dep and made it an extension. Instead using a hand rolled quadrature and testing against adaptive methods. All `Integrals.jl` methods still available via the extension. This choice was motivated by runtime and AD support.

**Merged pull requests:**
- chore: auto-increment version to 0.2.20 (#289) (@github-actions[bot])

- docs: show patch versions in site version dropdown (#291) (@seabbs-bot)

- chore(deps): update DynamicPPL requirement from 0.39, 0.40, 0.41 to 0.39, 0.40, 0.41, 0.42 (#293) (@dependabot[bot])

- chore(deps): update LogExpFunctions requirement from 0.3 to 0.3, 1.0 (#294) (@dependabot[bot])

- test: hanta latent delay model scaffold (no Rt) as feature integration target (#303) (@seabbs-bot)

- feat: Convolved distribution (sum of independent delays) (#306) (@seabbs-bot)

- test: AD coverage for existing main-package gaps (#311) (@seabbs-bot)

- chore: use template-expanding @doc and expand abbreviations in docstrings (#315) (@seabbs-bot)

- feat: pluggable integration with optional Integrals.jl extension (closes #208) (#321) (@seabbs-bot)

- feat(turing): per-record row dispatch — by-name events, Competing self-dispatch, horizon truncation (#362, #329) (#365) (@seabbs-bot)

- feat(composers): automatic batched/shared evaluation over many records (#364) (#369) (@seabbs-bot)

- feat: nested Competing self-dispatch in the composed-tree scorer (#333) (#373) (@seabbs-bot)

- feat(parallel): plain-branch conditioning + shared-primary wrapper (#368) (#375) (@seabbs-bot)

- feat(composers): vectorised dual-purpose per-record scoring + sampling (#376) (@seabbs-bot)

- feat(composers): mutual nesting of compose/select front-ends (#379) (@seabbs-bot)

- feat(composers): nested/Competing-aware full-path rand and predict_events (#380) (@seabbs-bot)

- feat: censoring-transparent params + update/build_priors ergonomics (#381) (@seabbs-bot)

- fix: unblock ExplicitImports CI and the bdbv Documenter build (#382) (@seabbs-bot)

- docs: composer toolkit getting-started tutorial (#383) (@seabbs-bot)

- feat: vectorised per-record branch_probs, nested trees, and Select top (#384) (@seabbs-bot)

- docs: rework bdbv page as a Bayesian-workflow tutorial (#385) (@seabbs-bot)

- docs(andv): real-time Andes virus delay case-study rework (#387) (@seabbs-bot)

**Closed issues:**
- Think about using IntegrationInteface over Integrals (#208)

- Consider latent model tooling for censored distributions (#253)

- feat: `Convolved` distribution — sum of independent delays (#295)

- feat: component-wise inner truncation in convolutions (#296)

- feat: truncation across chains — single-delay vs convolved denominators (#297)

- feat: tree-structured censored distribution (conjunctive + disjunctive nodes) (#298)

- feat: latent mode for primary-censored / double-interval-censored distributions (#299)

- feat: path ascertainment and branch weighting (real-time CFR worked example) (#300)

- test: cross-representation validation (marginal vs latent; recover bdbv + andv) (#301)

- docs: hanta/realtime walkthrough (+ real-time CFR example) (#302)

- Buildable features for the converged grammar (tracking) (#324)

- Design lessons and alternative approaches from EpiAware composable-models review (#328)

## v0.2.19

Released 2026-06-02. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.19).

[Diff since v0.2.18](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.18...v0.2.19)
- Added per backend code covergage for AD

- Improve the handling of Scenarios in AD benchmarking for enzyme to not use closures. Increase benchmark performance but no impact on realworld usage (benchmarks were unfair).

**Merged pull requests:**
- chore: auto-increment version to 0.2.19 (#268) (@github-actions[bot])

- test(ad): pass data via DI Constant context, drop Enzyme Duplicated (#284) (@seabbs-bot)

- ci(ad): per-backend code coverage via Codecov flags (#272) (#285) (@seabbs-bot)

- chore: pin JuliaFormatter to 2.5.5 (fix non-reproducible formatting CI) (#286) (@seabbs-bot)

- ci: full checkout in benchmark workflow (fix Project.toml not found) (#287) (@seabbs-bot)

**Closed issues:**
- Can we test code coverage of AD testing? (#272)

## v0.2.18

Released 2026-05-29. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.18).

[Diff since v0.2.17](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.17...v0.2.18)
- Add working support for Enzyme

- Add CI testing for all supported backends

- Add AD docs that show AD benchmarks

**Merged pull requests:**
- docs: use FlexiChains directly with pairplot (#236) (@seabbs-bot)

- fix(enzyme): direct EnzymeRules rule for _gamma_cdf (#259) (#262) (@seabbs-bot)

- fix: avoid CDF-saturation guard at distribution boundary (#249) (#265) (@seabbs-bot)

- chore: auto-increment version to 0.2.18 (#266) (@github-actions[bot])

- fix: prepare DIT scenarios at real parameter point for Mooncake (#258) (#271) (@seabbs-bot)

- fix: route IntervalCensored Gamma CDF through _gamma_cdf (#257) (#273) (@seabbs-bot)

- fix(enzyme): add gamma rule, promote reverse mode to full (#263) (#274) (@seabbs-bot)

- Add a rule for Mooncake forward  (#275) (@seabbs-bot)

- docs: streamline AD backends page and sync README badges (#277) (@seabbs-bot)

- docs: colour AD per-scenario plot by family, shape by mode (#282) (@seabbs-bot)

**Closed issues:**
- Add an integration test to Enzyme? (#151)

- Autodiff failure for some reverse mode backends: `Mooncake` and `Enzyme` (#190)

- Switch example AD backends to something faster/more trendy in tutorials etc. (#191)

- AD gradients: IntervalCensored + Gamma fails with Dual types (ForwardDiff/ReverseDiff) (#217)

- Enzyme internal assertion in double_interval_censored (rewrite_union_returns_as_ref[2]) (#221)

- Enzyme EnzymeNoTypeError on Vector{Truncated{IntervalCensored}} collection (#222)

- AD backends with broken gradients: Enzyme forward, Enzyme reverse, Mooncake, ReverseDiff(compile=true) (#225)

- Debug plan for broken AD backends (#225 follow-up) (#226)

- Add weighted and exponentially-tilted scenarios to AD test matrix (#227)

- How best to use flexichains with pairplot (#228)

- Regression: ReverseDiff gradient incorrect on PrimaryCensored LogNormal+Uniform numerical after #230 (#249)

- Use Mooncake.TestUtils.test_rule to validate the Mooncake extension rule (#251)

- IntervalCensored Gamma: route CDF computation through _gamma_cdf to close #217 (#257)

- DIT.test_differentiation errors on Mooncake for primary-censored Gamma/Weibull paths (#258)

- Enzyme.@import_rrule produces wrong k-partial for _gamma_cdf rrule (#259)

- Enzyme scenario-level failures persist after the direct _gamma_cdf rule (#259) (#263)

- Make AD tests their own test CI for each backend? (#269)

- Mooncake forward mode lacks a _gamma_cdf rule (#270)

- Improve AD page in docs (#276)

- Enzyme forward: Uniform-primary delay constructors trip mixed-activity jl_new_struct check (#278)

## v0.2.17

Released 2026-05-27. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.17).

[Diff since v0.2.16](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.16...v0.2.17)
- Switch to `AoG` for all docs plotting

- Switch to using `Mooncake` in the `Turing` fitting docs.

**Merged pull requests:**
- docs: migrate plotting to AlgebraOfGraphics (#256) (@seabbs-bot)

- chore: auto-increment version to 0.2.17 (#261) (@github-actions[bot])

- docs: use Mooncake AD backend in Turing tutorial (#264) (@seabbs-bot)

## v0.2.16

Released 2026-05-27. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.16).

[Diff since v0.2.15](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.15...v0.2.16)
- Adds a AD testing grid using DifferentiationInterfaceTest and adds a AD benchmark page to the documentation

- Adds a custom rule for `gamma_inc` for `Chainrules` (targetting a package internal wrapper `_gamma_inc`) and lifts this to be a rule for `Enzyme`, `Mooncake`, and `ReverseDiff`.

- Switches the default quadrature approach to be a fixed grid approach as this works better with AD methods.

**Closed issues:**
- Add unit tests and benchmarks for gradient computation (#169)

## v0.2.15

Released 2026-05-05. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.15).

[Diff since v0.2.14](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.14...v0.2.15)

Bump Turing compat.

**Merged pull requests:**
- chore: auto-increment version to 0.2.15 (#247) (@github-actions[bot])

## v0.2.14

Released 2026-05-05. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.14).

[Diff since v0.2.13](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.13...v0.2.14)

Bump Turing compat.

## v0.2.13

Released 2026-04-28. [Read it on GitHub](https://github.com/EpiAware/CensoredDistributions.jl/releases/tag/v0.2.13).

[Diff since v0.2.12](https://github.com/EpiAware/CensoredDistributions.jl/compare/v0.2.12...v0.2.13)

Bump Turing compat.

**Merged pull requests:**
- chore: auto-increment version to 0.2.13 (#231) (@github-actions[bot])

- chore(deps): update Turing requirement from 0.42, 0.43 to 0.42, 0.43, 0.44 (#242) (@dependabot[bot])

Every release, including any older than those above, is listed on the [releases page](https://github.com/EpiAware/CensoredDistributions.jl/releases).
