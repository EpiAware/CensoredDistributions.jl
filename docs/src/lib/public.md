# [Public Documentation](@id public-api)

Documentation for `CensoredDistributions`'s public interface.

```@docs
CensoredDistributions.CensoredDistributions
```

## Contents

```@contents
Pages = ["public.md"]
Depth = 2:2
```

## Index

```@index
Pages = ["public.md"]
```

## Public API

```@docs
CensoredDistributions.AbstractPrimaryCensored
CensoredDistributions.CensoringIndicator
CensoredDistributions.ExponentiallyTilted
CensoredDistributions.IntervalCensored
CensoredDistributions.Latent
CensoredDistributions.PrimaryCensored
CensoredDistributions.PrimaryConditional
CensoredDistributions.PrimaryEvent
CensoredDistributions.censored_logmass
CensoredDistributions.double_interval_censored
CensoredDistributions.get_dist(::CensoredDistributions.PrimaryCensored)
CensoredDistributions.get_dist(::CensoredDistributions.IntervalCensored)
CensoredDistributions.get_dist(::CensoredDistributions.Latent)
CensoredDistributions.get_dist(::PrimaryConditional)
CensoredDistributions.get_primary_event
CensoredDistributions.indicate_censoring
CensoredDistributions.interval_censored
CensoredDistributions.interval_width
CensoredDistributions.is_regular_intervals
CensoredDistributions.latent
CensoredDistributions.marginal
CensoredDistributions.primary_censored
CensoredDistributions.primary_event_on
CensoredDistributions.solver_method
```
