# Public API declarations (public but not exported).

# Core distribution types
public PrimaryCensored
public IntervalCensored

# Accessors for the censoring wrappers, so extensions in other packages use
# only public API.
public interval_width, is_regular_intervals, boundaries
public get_primary_event, solver_method

# Window mass of a primary-censored law, and per-record primary windows.
public censored_logmass, primary_event_on
public CensoringIndicator

# The latent event-time wrapper (public but not exported; `latent` builds it).
public Latent

# `PrimaryConditional` and `PrimaryEvent` are exported from the main module (the
# latent-form observation distributions). `_SecondaryConditional` and
# `_BatchedPrimaryConditional`, the internal kernels underneath them, stay
# private.

# The primary-censored family supertype (public but not exported).
public AbstractPrimaryCensored

# Solver method supertype, re-exposed from ConvolvedDistributions.
# `AnalyticalSolver` and `NumericSolver` are exported in the main module.
public AbstractSolverMethod
