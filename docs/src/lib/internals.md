# Internal Documentation

Documentation for `CensoredDistributions`'s internal interface.

## Contents

```@contents
Pages = ["internals.md"]
Depth = 2:2
```

## Index

```@index
Pages = ["internals.md"]
```

## Internal API

```@docs
CensoredDistributions._BatchedPrimaryConditional
CensoredDistributions._SecondaryConditional
CensoredDistributions._SharedPrimaryConditional
CensoredDistributions._ShiftedDelayCore
CensoredDistributions._cdf_ad_safe
CensoredDistributions._check_dist
CensoredDistributions._collect_unique_boundaries
CensoredDistributions._compute_boundary_cdfs
CensoredDistributions._compute_pdfs_with_cache
CensoredDistributions._dist_eltype
CensoredDistributions._initial_mean
CensoredDistributions._initial_quantile
CensoredDistributions._insupport
CensoredDistributions._logcdf_ad_safe
CensoredDistributions._lookup_boundary_cdf
CensoredDistributions._params
CensoredDistributions._partype
CensoredDistributions._score
CensoredDistributions.ccdf(::PrimaryConditional, ::Real)
CensoredDistributions.ccdf(::CensoredDistributions.CensoringIndicator, ::Real)
CensoredDistributions.ccdf(::CensoredDistributions.CensoringIndicator, ::NamedTuple{(:value, :censored)})
CensoredDistributions.cdf(::CensoredDistributions.IntervalCensored, ::Real)
CensoredDistributions.cdf(::PrimaryConditional, ::Real)
CensoredDistributions.cdf(::ExponentiallyTilted, ::Real)
CensoredDistributions.cdf(::CensoredDistributions.CensoringIndicator, ::Real)
CensoredDistributions.cdf(::CensoredDistributions.CensoringIndicator, ::NamedTuple{(:value, :censored)})
CensoredDistributions.logccdf(::PrimaryConditional, ::Real)
CensoredDistributions.logccdf(::CensoredDistributions.CensoringIndicator, ::Real)
CensoredDistributions.logccdf(::CensoredDistributions.CensoringIndicator, ::NamedTuple{(:value, :censored)})
CensoredDistributions.logcdf(::CensoredDistributions.IntervalCensored, ::Real)
CensoredDistributions.logcdf(::PrimaryConditional, ::Real)
CensoredDistributions.logcdf(::ExponentiallyTilted, ::Real)
CensoredDistributions.logcdf(::CensoredDistributions.CensoringIndicator, ::Real)
CensoredDistributions.logcdf(::CensoredDistributions.CensoringIndicator, ::NamedTuple{(:value, :censored)})
CensoredDistributions.loglikelihood(::CensoredDistributions.CensoringIndicator, ::NamedTuple{(:values, :censored)})
CensoredDistributions.loglikelihood(::CensoredDistributions.CensoringIndicator, ::NamedTuple{(:value, :censored)})
CensoredDistributions.logpdf
CensoredDistributions.mean(::CensoredDistributions.Latent)
CensoredDistributions.mean(::ExponentiallyTilted)
CensoredDistributions.median(::ExponentiallyTilted)
CensoredDistributions.pdf
CensoredDistributions.quantile(::CensoredDistributions.IntervalCensored, ::Real)
CensoredDistributions.quantile(::PrimaryConditional, ::Real)
CensoredDistributions.quantile(::ExponentiallyTilted, ::Real)
CensoredDistributions.rand
CensoredDistributions.std(::ExponentiallyTilted)
CensoredDistributions.support
CensoredDistributions.var(::ExponentiallyTilted)
```
