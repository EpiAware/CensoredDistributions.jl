# Public API — CensoredDistributions.jl

CensoredDistributions: censored and truncated delay distributions for
epidemiological data.

Builds the observed-delay distribution from a delay distribution by primary
event censoring ([`primary_censored`](@ref)), secondary interval censoring
([`interval_censored`](@ref)) and right truncation, combined in
[`double_interval_censored`](@ref). Every censored law supports the standard
Distributions.jl methods (`pdf`, `cdf`, `logpdf`, `quantile`, `rand`) and
automatic differentiation, so it can be fitted directly with Turing.jl or any
DifferentiationInterface backend.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = double_interval_censored(
           LogNormal(1.5, 0.75), Uniform(0, 1); upper = 10, interval = 1);

julia> round(pdf(d, 3.0); digits = 4)  # mass of the day starting at 3
0.1801
```

## `AbstractPrimaryCensored`

    AbstractPrimaryCensored

Supertype of the primary-censored family the package dispatches on:
`PrimaryCensored` (the primary-event-censored delay) and the latent
`PrimaryConditional` (the secondary conditioned on a realised primary). Core CD,
distinct from interval censoring, and it stays in the package. Univariate and
continuous, so non-parametric.

Required of a concrete subtype:

- `get_dist(d)` — the underlying delay distribution;
- `params(d)`;
- `logpdf(d, x)` finite on its support;
- `Base.show(io, d)`.

`double_interval_censored` is a constructor function, not a type: it returns a
pipeline (`interval_censored(truncated(primary_censored(...)))`) whose object
type is the outer wrapper, so there is no `DoubleIntervalCensored` type to place
under this supertype.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using CensoredDistributions: AbstractPrimaryCensored

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> d isa AbstractPrimaryCensored
true

julia> PrimaryConditional(d, 0.5) isa AbstractPrimaryCensored
true

julia> interval_censored(d, 1.0) isa AbstractPrimaryCensored
false
```

## `CensoringIndicator`



A distribution wrapper that lets a per-record `Bool` flag select, at
scoring time, between the density of a distribution's censored (or
truncated, or interval-censored) form and the exact density of its
unwrapped form.

A dataset often mixes exact observations with bounded ones: some records
observed precisely, others only known to fall in an interval, or only
known to not yet have occurred by some time. `CensoringIndicator` lets
such a dataset be scored in one pass without splitting the data by
observation type: the wrapped distribution `dist` supplies the bounded
(censored) contribution directly, and its unwrapped form (via
[`get_dist`](@ref)) supplies the exact contribution.

`pdf`, `logpdf`, `cdf`, `logcdf`, `ccdf`, and `logccdf` all recognise a
joint observation `(value, censored)` and dispatch on `censored` the same
way; `quantile`, sampling, and the other basic distribution methods take
no observation to branch on, so they delegate directly to the wrapped
`dist`, exactly as if no indicator had been supplied.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> delay = LogNormal(1.5, 0.75);

julia> ic = interval_censored(delay, 1.0);  # whole-day bins

julia> d = indicate_censoring(ic);

julia> # A record only known to fall in its day-bin scores against the
       # interval-censored form, as a censored leaf with no indicator does.
       logpdf(d, (value = 2.0, censored = true)) == logpdf(ic, 2.0)
true

julia> # A record observed exactly scores against the underlying LogNormal.
       logpdf(d, (value = 2.0, censored = false)) == logpdf(delay, 2.0)
true
```

## `ExponentiallyTilted`


A continuous distribution on interval [min, max] with exponential tilting
controlled by parameter r. This distribution generalises the uniform
distribution by allowing exponential weighting of values within the interval.

# Mathematical Definition

The probability density function is:
```math
f(x) = \frac{r \exp(r(x - \text{min}))}{(\exp(r(\text{max} - \text{min})) - 1)}
```
for x ∈ [min, max] and r ≠ 0.

The cumulative distribution function is:
```math
F(x) = \frac{\exp(r(x - \text{min})) - 1}{\exp(r(\text{max} - \text{min})) - 1}
```
for x ∈ [min, max].

The quantile function (inverse CDF) is:
```math
F^{-1}(p) = \text{min} +
\frac{1}{r} \log\left(1 + p(\exp(r(\text{max} - \text{min})) - 1)\right)
```
for p ∈ [0, 1].

When r → 0, all functions reduce to the uniform distribution on [min, max].
- For r > 0: distribution is tilted towards higher values (increasing density)
- For r < 0: distribution is tilted towards lower values (decreasing density)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = ExponentiallyTilted(0.0, 1.0, 1.5);  # tilted towards later times

julia> round(cdf(d, 0.5); digits = 4)
0.3208

julia> round(mean(d); digits = 4)  # above the Uniform(0, 1) mean of 0.5
0.6206

julia> d_low = ExponentiallyTilted(0.0, 1.0, -1.5);  # towards earlier times

julia> round(mean(d_low); digits = 4)
0.3794
```



Create an exponentially tilted distribution.

An exponentially tilted distribution on interval [min, max] with growth rate r.
For r > 0, the distribution is tilted towards higher values; for r < 0, towards
lower values. When r ≈ 0, it approaches a uniform distribution.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d1 = ExponentiallyTilted(0.0, 1.0, 2.0);  # exponentially increasing

julia> round(pdf(d1, 0.5); digits = 4)
0.8509

julia> d3 = ExponentiallyTilted(0.0, 1.0, 1e-10);  # nearly uniform (small r)

julia> round(pdf(d3, 0.5); digits = 4)
1.0

julia> all(x -> 0 <= x <= 1, rand(d3, 5))
true
```

## `IntervalCensored`



Interval-censored distribution where continuous values are observed only within
intervals.

Supports both:
- Regular intervals: fixed-width intervals (e.g., daily reporting)
- Arbitrary intervals: custom interval boundaries

## `Latent`



Latent-variable wrapper turning a primary-censored delay into its latent
representation, sampling the primary event time rather than integrating it out.

A latent primary-censored delay is multivariate over the event times
`[primary, observed]`: the primary event time is a sampled latent variable
rather than integrated out. `rand` produces `[primary, observed]` and
`logpdf([primary, observed])` is the primary prior plus the conditional of the
observed time given the primary.

Marginal versus latent is dispatch on the type: the plain
[`PrimaryCensored`](@ref) is the univariate marginal default, and wrapping it in
`Latent` selects the latent representation. Construct via [`latent`](@ref).

The `dist` field holds the wrapped primary-censored distribution.

# See also
- [`latent`](@ref): constructor
- [`PrimaryConditional`](@ref): the distribution of the observed time given the
  primary, scored and sampled here
- [`get_primary_event`](@ref): the primary prior sampled here

## `PrimaryCensored`


Represents the distribution of observed delays when the primary event time is
subject to censoring.

A thin wrapper over `ConvolvedDistributions.Convolved((primary_event, dist))`,
held in the `convolved` field, to which every evaluation delegates.
Keeping a dedicated type lets other packages dispatch on a primary-censored
delay, and keeps the delay and primary event readable through
[`get_dist`](@ref) and [`get_primary_event`](@ref).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(Gamma(2.0, 1.5), Uniform(0, 1));

julia> d isa CensoredDistributions.PrimaryCensored
true

julia> get_dist(d)
Gamma distribution
Parameters:
  α = 2.0
  θ = 1.5

julia> round(cdf(d, 3.0); digits = 4)
0.494
```

# See also
- [`primary_censored`](@ref): Constructor function

## `PrimaryConditional`



Conditional distribution of the observed time given a realised primary `p`.

For a primary-censored distribution `d` with delay `get_dist(d)`, the observed
time is the primary plus the delay, so conditioning on a realised primary `p`
shifts the delay: `logpdf` scores `logpdf(get_dist(d), y - p)` (support `y > p`)
and `rand` returns `p + rand(get_dist(d))`.

When the distribution also carries secondary interval censoring and/or
truncation (a [`double_interval_censored`](@ref) pipeline), those modifiers are
kept on the secondary: conditioning on `p` keeps the interval censoring and the
truncation on the total time `p + delay`, rather than stripping to the bare
continuous delay. When truncated, `PrimaryConditional` carries the marginal
truncation normaliser ``Z_{\text{marg}} = P(L \le P + S \le U)`` (read from
the pipeline's `Truncated` wrapper when present), so that
`pdf(PrimaryEvent(d), p) * pdf(PrimaryConditional(d, p), y)` equals the exact
truncated joint density and integrates over `p` to `pdf(marginal(d), y)`. For a
fixed `p`, `sum_y pdf(PrimaryConditional(d, p), y) = Z_p / Z_{\text{marg}}`
rather than `1`, while `rand` draws from the conditional total restricted to
the truncation window.

This is the single source of the conditional that [`Latent`](@ref) scores and
samples: `logpdf(PrimaryConditional(d, p), y)` scores an observed `y` and
`rand(PrimaryConditional(d, p))` draws one, with `p` the realised primary event
time. It depends only on Distributions, so it plugs into a probabilistic program
without pulling in Turing.

The `dist` field holds the primary-censored distribution (or the
interval/truncation pipeline over it); the `p` field holds the realised primary
event time.

# See also
- [`Latent`](@ref): the joint that reuses this conditional
- [`get_dist`](@ref): the delay distribution scored here



Batched conditional distribution of observed delays given realised primaries.

`PrimaryConditional(dists, ps)` is a multivariate distribution over a vector of
per-record distributions, scoring each observed delay against its own primary in
one pass, so `logpdf(PrimaryConditional(dists, ps), obs)` replaces a per-record
loop. Per-record windows may differ. This complements the scalar
`PrimaryConditional(dist, p::Real)` kernel (see the struct docstring).

Each record's observed delay cannot precede its primary, so the secondary is
truncated below by the primary (see [`get_primary_event`](@ref)); a primary at
or after its whole interval is infeasible and scores `-Inf`.

# Arguments
- `dists`: a vector of per-record censored distributions.
- `ps`: the realised primary event time per record.

# See also
- [`PrimaryEvent`](@ref): the distribution of the primary event times these
  condition on.



Conditional distribution of a vector of observed delays that share one censored
distribution, given each record's realised primary.

`PrimaryConditional(d, ps)` scores every observed delay against `d` conditional
on its own primary in `ps`, in one vectorised pass (one AD tape for a regular
interval), so `logpdf(PrimaryConditional(d, ps), ys)` replaces a per-record
loop. Use the vector-of-distributions form when the per-record windows differ.

# Arguments
- `d`: a censored distribution shared by every record (for example a
  [`double_interval_censored`](@ref) distribution, optionally
  [`latent`](@ref)-wrapped).
- `ps`: the realised primary event time per record.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = double_interval_censored(
           LogNormal(1.5, 0.75), Uniform(0, 1); upper = 10, interval = 1
       );

julia> ps = [0.2, 0.5, 0.9];

julia> logpdf(PrimaryConditional(d, ps), [3.0, 4.0, 2.0]) ≈
           sum(logpdf.(PrimaryConditional.(Ref(d), ps), [3.0, 4.0, 2.0]))
true
```

## `PrimaryEvent`



Prior over the within-window primary event time(s) of a latent fit, extracted
from the censored distribution(s) with [`get_primary_event`](@ref) so the user
feeds the delay distribution and `PrimaryEvent` pulls out the primary.

- `PrimaryEvent(d)` (scalar): the single record's primary prior,
  `get_primary_event(d)`; `rand(PrimaryEvent(d))` draws its one primary.
- `PrimaryEvent(dists)` (vector): the product of the per-record primary priors,
  so the per-record windows may differ and `rand(PrimaryEvent(dists))` draws
  one primary per record. The product form is a
  `Distributions.product_distribution`, which links natively when used as a
  prior in a probabilistic program.

# Arguments
- `d` / `dists`: a censored distribution or a vector of them (for example
  [`double_interval_censored`](@ref) distributions, optionally
  [`latent`](@ref)-wrapped).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> delay = LogNormal(1.5, 0.75);

julia> d1 = double_interval_censored(
           delay, Uniform(0, 1); upper = 8, interval = 1
       );

julia> d2 = double_interval_censored(
           delay, Uniform(0, 3); upper = 12, interval = 3
       );

julia> prior = PrimaryEvent([d1, d2]);  # product over per-record priors

julia> length(rand(prior))  # one primary per record
2

julia> logpdf(prior, [0.5, 1.5]) ≈ log(1 / 3)  # a plain distribution
true

julia> PrimaryEvent(d1)  # scalar: one record's primary prior
Uniform distribution
Parameters:
  a = 0.0
  b = 1.0
```

# See also
- [`PrimaryConditional`](@ref): the distribution of the observed delays given
  these primaries.
- [`get_primary_event`](@ref): the per-record primary prior read here.

## `censored_logmass`



Log probability that a primary-censored observation falls in `[lower, upper)`.

Returns ``\log P(\text{lower} \le X + P < \text{upper})`` for the delay `X`
and primary event `P` of `d`. The difference is taken in log space with
`logsubexp`: from the log CDFs in the lower body, and from the log survival
functions once the window starts in the upper tail, so a far-tail window keeps
its precision. An empty window (`upper <= lower`) gives `-Inf`.

A defective delay (total mass below one) is handled: the CDF tops out at the
occurrence probability, so `upper = Inf` gives the log of the occurrence
probability minus the CDF at `lower`, the probability the event is observed at
or after `lower`. This is not `logccdf(d, lower)`, which also counts the mass
of events that never occur.

# Arguments
- `d`: a primary-censored law, from [`primary_censored`](@ref); build it once
  and reuse it across many windows.
- `lower`, `upper`: the window `[lower, upper)`; `upper` may be `Inf`.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using CensoredDistributions: censored_logmass

julia> d = primary_censored(Gamma(2.0, 1.5), Uniform(0, 1));

julia> censored_logmass(d, 2.0, 4.0) ≈ log(cdf(d, 4.0) - cdf(d, 2.0))
true

julia> censored_logmass(d, 4.0, 2.0)  # empty window
-Inf

julia> censored_logmass(d, 2.0, Inf) ≈ logccdf(d, 2.0)  # a proper delay
true
```

# See also
- [`primary_censored`](@ref): build the censored law once and reuse it
- [`primary_event_on`](@ref): re-support a primary event on a record's window

## `double_interval_censored`



Create a distribution that combines primary interval censoring, optional
truncation, and optional secondary interval censoring in the correct order.

This is a convenience function that applies the following transformations in
sequence:
1. Primary event censoring using `primary_censored(dist, primary_event)`
2. Truncation using `truncated(dist; lower=lower, upper=upper)` (if bounds are
   provided)
3. Secondary interval censoring using `interval_censored(dist, interval)` (if
   interval is provided)

The order of operations ensures mathematical correctness, particularly that
truncation occurs before secondary interval censoring.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The primary event time distribution, e.g. `Uniform(0, 1)`
  for a daily primary window.

# Keyword Arguments
- `lower`: Lower truncation bound. If `nothing`, no lower truncation is applied.
- `upper`: Upper truncation bound (e.g., observation time `D`). If `nothing`,
  no upper truncation is applied.
- `interval`: Secondary censoring interval width (e.g., daily reporting). If
  `nothing`, no interval censoring is applied.
- `method`: Primary-censoring solver method and quadrature payload; see
  [`primary_censored`](@ref). Passing a concrete method keeps the return type
  concrete when the delay parameters are runtime values.

`lower` and `upper` may also be vectors of per-record bounds (e.g. each record's
time from primary event to the end of follow-up). The result is then a product
of one law per record, so `logpdf(d, x)` scores record `i` against its own
bounds. A scalar bound is shared by every record, and two vector bounds must
have the same length.

# Returns
A composed distribution that can be used with all standard `Distributions.jl`
methods (`rand`, `pdf`, `cdf`, etc.).
With vector bounds, a product of per-record laws (`logpdf`, `rand` and friends
act record by record).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> delay = LogNormal(1.5, 0.75);

julia> pe = Uniform(0, 1);  # daily primary event window

julia> dist1 = double_interval_censored(delay, pe);  # primary censoring only

julia> dist2 = double_interval_censored(delay, pe; upper = 10);  # truncated

julia> dist3 = double_interval_censored(delay, pe; interval = 1);  # censored

julia> dist4 = double_interval_censored(delay, pe; upper = 10, interval = 1);

julia> round(pdf(dist4, 3.0); digits = 4)  # mass of the day starting at 3
0.1801

julia> round(cdf(dist4, 7.0); digits = 4)
0.8952

julia> round(ccdf(dist4, 5.0); digits = 4)  # survival function
0.2791

julia> quantile(dist4, 0.25), quantile(dist4, 0.5), quantile(dist4, 0.95)
(2.0, 4.0, 8.0)

julia> all(s -> isinteger(s) && 0 <= s < 10, rand(dist4, 100))
true

julia> dist5 = double_interval_censored(delay, Uniform(0, 2));

julia> CensoredDistributions.get_primary_event(dist5)
Uniform distribution
Parameters:
  a = 0.0
  b = 2.0

julia> ub = [12, 9, 10];

julia> dist6 = double_interval_censored(delay, pe; upper = ub, interval = 1);

julia> length(dist6)  # one law per record, each with its own bound
3

julia> round(logpdf(dist6, [4, 6, 3]); digits = 4)
-5.9091
```

# Mathematical Background
This function implements the complete workflow for handling censored delay
distributions as described in [park2024estimating](@cite) and
[charniga2024best](@cite):

1. **Primary censoring**: Accounts for uncertainty in the primary event timing
2. **Truncation**: Handles observation windows and finite study periods
3. **Secondary censoring**: Models interval censoring effects (e.g., daily
   reporting)

## `get_dist`


The delay distribution of a primary-censored distribution.

Returns the distribution of times from the primary event to observation.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> get_dist(primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1)))
LogNormal distribution
Parameters:
  μ = 1.5
  σ = 0.75
```


The continuous distribution an interval-censored distribution discretises.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> get_dist(interval_censored(Normal(5, 2), 1.0))
Normal distribution
Parameters:
  μ = 5.0
  σ = 2.0
```


Extract the delay distribution from a latent distribution.

Walks censoring, truncation, and latent wrappers down to the underlying
[`PrimaryCensored`](@ref) node and returns its delay distribution without
stripping wrappers inside `PrimaryCensored`.


Extract the delay distribution from a primary-conditional distribution.

Walks censoring, truncation, and latent wrappers down to the underlying
[`PrimaryCensored`](@ref) node so the returned delay matches [`Latent`](@ref)
and [`PrimaryCensored`](@ref) regardless of intermediate wrappers.

## `get_primary_event`


Extract the primary event time distribution from a primary-censored distribution
or a censoring, truncation, or latent pipeline over one.

Returns the distribution of primary event times within the censoring window.
For a [`double_interval_censored`](@ref) or [`latent`](@ref) pipeline, this
walks the [`IntervalCensored`](@ref), `Truncated`, and [`Latent`](@ref)
wrappers down to the underlying [`PrimaryCensored`](@ref) node.

# Arguments
- `d`: A primary-censored distribution (or pipeline over one).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> CensoredDistributions.get_primary_event(d)
Uniform distribution
Parameters:
  a = 0.0
  b = 1.0
```

## `indicate_censoring`



Wrap `dist` so that `pdf`, `logpdf`, `cdf`, `logcdf`, `ccdf`, and `logccdf`
on a joint observation `(value, censored)` can select the censored
contribution (`dist` itself) or the exact contribution (`dist` unwrapped
one level via [`get_dist`](@ref)) per record.

`dist` is typically already a censored, truncated, or interval-censored
distribution (e.g. built with [`interval_censored`](@ref),
[`primary_censored`](@ref), `Distributions.censored`, or
`Distributions.truncated`); the exact contribution is derived from it via
`get_dist`, so no second distribution needs to be constructed or kept in
sync by the caller.

# Arguments
- `dist`: The (typically censored/truncated) distribution to wrap.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> ic = interval_censored(LogNormal(1.5, 0.75), 1.0);

julia> d = indicate_censoring(ic);

julia> round(logpdf(d, (value = 2.0, censored = true)); digits = 4)
-1.8627
```

# See also
- [`CensoringIndicator`](@ref): the wrapper type this constructs.
- [`get_dist`](@ref): how the exact contribution's distribution is derived.

## `interval_censored`



Construct an interval-censored distribution with regular intervals.

Creates a distribution where observations are censored to regular intervals of
width `interval`, starting from 0. For example, with `interval=1`, observations
fall into [0,1), [1,2), [2,3), etc.

# Arguments
- `dist`: The underlying continuous distribution
- `interval`: Width of regular intervals (must be positive)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 1.0);  # daily reporting intervals

julia> round(pdf(d, 5.0); digits = 4)  # mass of the interval containing 5
0.1915

julia> quantile(d, 0.25)  # 25th percentile, an interval boundary
3.0
```



Construct an interval-censored distribution with arbitrary intervals.

Creates a distribution where observations are censored to specified intervals
defined by the boundaries. For example, with `boundaries=[0, 2, 5, 10]`,
observations fall into [0,2), [2,5), or [5,10), each recorded at its interval's
start.

Mass outside the boundaries is kept rather than dropped: values below the first
boundary are recorded at the first boundary, and values at or above the last
boundary at the last boundary. With `[0, 2, 5, 10]` the masses sit on 0, 2, 5
and 10 and sum to one (to the occurrence probability for a defective law), and
`pdf`, `cdf`, `rand` and `quantile` all use this convention.

# Arguments
- `dist`: The underlying continuous distribution
- `boundaries`: Vector of interval boundaries (must be sorted and strictly
  increasing, minimum length 2)

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> age_groups = [0, 18, 65, 100];

julia> age_dist = interval_censored(Normal(40, 20), age_groups);

julia> quantile(age_dist, 0.75)  # 75th percentile, a boundary value
18
```

## `interval_width`


The width of the regular intervals `d` censors to.

Only defined when [`is_regular_intervals`](@ref) is `true`.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 0.5);

julia> CensoredDistributions.interval_width(d)
0.5
```

## `is_regular_intervals`


Whether `d` censors to regular intervals of a fixed width.

Returns `true` when `d` was built from a single interval width and `false` when
it was built from a vector of boundaries.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = interval_censored(Normal(5, 2), 1.0);

julia> CensoredDistributions.is_regular_intervals(d)
true
```

## `latent`



Turn a primary-censored distribution into its latent representation.

Returns a [`Latent`](@ref) multivariate distribution over `[primary, observed]`.
A draw is a labelled `NamedTuple` `(primary = ..., observed = ...)`.

# Arguments
- `d`: A primary-censored distribution (for example from
  [`primary_censored`](@ref)).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> x = rand(latent(d));  # a labelled (primary, observed) record

julia> keys(x)
(:primary, :observed)

julia> 0 <= x.primary <= 1 && x.observed > x.primary
true
```

# See also
- [`marginal`](@ref): the inverse, recovering the wrapped marginal
  distribution.

## `marginal`



Recover the marginal distribution a [`latent`](@ref) wraps (the inverse of
`latent`).

`marginal(d)` is the inverse of [`latent`](@ref): it unwraps a [`Latent`](@ref)
back to the marginal distribution it carries, so `marginal(latent(d)) == d`. It
is idempotent, so a distribution that is not a `Latent` is returned unchanged,
giving
`marginal(d) == d` and `marginal(marginal(x)) == marginal(x)`. Use it to move
from the per-event latent view back to the collapsed marginal observed view.

# Arguments
- `d`: A [`Latent`](@ref) to unwrap, or any distribution (returned unchanged).

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> marginal(latent(d)) == d
true
```

# See also
- [`latent`](@ref): the forward direction this inverts.

## `primary_censored`


Create a primary event censored distribution.

Models a process where a primary event occurs within a censoring window,
followed by a delay. The primary event time is not observed directly but is
known to fall within the censoring distribution's support. The observed time is
the sum of the primary event time and the delay.

# Method Selection

The distribution wraps `ConvolvedDistributions.Convolved((primary_event, dist))`
and every evaluation delegates to it.
The `method` keyword selects the evaluation path and carries the quadrature
payload, exactly as in ConvolvedDistributions (import the solver types from
there):
- `AnalyticalSolver(payload)` (the default): closed forms where
  ConvolvedDistributions has one for the pair (for a `Uniform` primary event
  these include Gamma, LogNormal, Weibull, Exponential, Normal, Beta, Erlang,
  Chisq, Pareto and InverseGamma delays), falling back to quadrature
  otherwise.
- `NumericSolver(payload)`: always uses quadrature, which may be useful for
  certain AD backends or when debugging.

The default payload is `GaussLegendre(; n = 8)`, eight nodes per panel of
ConvolvedDistributions' quantile-panelled quadrature, which keeps the error
below 1e-7 on heavy-tailed delays at half the cost of a 64-node rule. Pass
another `GaussLegendre(; n)`, or e.g. `QuadGKJL()` with Integrals.jl loaded,
for more nodes or adaptive accuracy, as in
`method = NumericSolver(GaussLegendre(; n = 16))`. `AnalyticalSolver()` and
`NumericSolver()` with no payload use the 8-node default. An explicit
`GaussLegendre(; n = 64)` has the same type as ConvolvedDistributions' default
payload, so it is replaced by the 8-node rule too; use another node count.

# Arguments
- `dist`: The delay distribution from primary event to observation
- `primary_event`: The distribution of primary event times within the window

# Keyword Arguments
- `method`: The solver method and its quadrature payload (see above). Defaults
  to `AnalyticalSolver(GaussLegendre(; n = 8))`.

This is useful for modeling:
- Infection-to-symptom onset times when infection time is uncertain
- Exposure-to-outcome delays with uncertain exposure timing
- Any process where the initiating event time has uncertainty

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> incubation = LogNormal(1.5, 0.75);  # delay distribution

julia> infection_window = Uniform(0, 1);  # daily infection window

julia> d = primary_censored(incubation, infection_window);

julia> round(pdf(d, 2.0); digits = 4)  # density at 2 days
0.1183

julia> round(cdf(d, 5.0); digits = 4)  # probability by 5 days
0.5011

julia> round(quantile(d, 0.5); digits = 4)  # median
4.9909

julia> using ConvolvedDistributions: NumericSolver

julia> d_numeric = primary_censored(incubation, infection_window;
                                    method = NumericSolver());

julia> round(cdf(d_numeric, 5.0); digits = 4)
0.5011
```

# See also
- [`PrimaryCensored`](@ref): The returned type

## `primary_event_on`



The primary event law `pe` re-supported on the window `[lower, upper]`.

Use it when each record carries its own primary window: build the
primary-censored law with `primary_event_on(pe, lower, upper)` in place of
`pe`. A `Uniform` becomes `Uniform(lower, upper)`, and an
[`ExponentiallyTilted`](@ref) keeps its growth rate on the new window. Other
primary event laws throw an `ArgumentError` until they have a rule.

# Arguments
- `pe`: the primary event law.
- `lower`, `upper`: the record's primary window.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using CensoredDistributions: primary_event_on

julia> u = primary_event_on(Uniform(0, 1), 2.0, 5.0);

julia> (minimum(u), maximum(u))
(2.0, 5.0)

julia> pe = primary_event_on(ExponentiallyTilted(0.0, 1.0, 1.5), 2.0, 3.0);

julia> (minimum(pe), maximum(pe), pe.r)
(2.0, 3.0, 1.5)
```

## `solver_method`


The solver method `d` uses for evaluation.

Returns a ConvolvedDistributions solver method, e.g. `AnalyticalSolver` or
`NumericSolver`.

# Examples
```jldoctest
julia> using CensoredDistributions, Distributions

julia> using ConvolvedDistributions: AnalyticalSolver

julia> d = primary_censored(LogNormal(1.5, 0.75), Uniform(0, 1));

julia> CensoredDistributions.solver_method(d) isa AnalyticalSolver
true
```
