# Public API declarations (public but not exported).

# Core distribution types
public PrimaryCensored
public IntervalCensored
public Weighted

# Accessors for the censoring wrappers, so extensions in other packages use
# only public API.
public interval_width, is_regular_intervals, boundaries
public get_primary_event, solver_method
public CensoringIndicator

# Solver method supertype, re-exposed from ConvolvedDistributions.
# `AnalyticalSolver` and `NumericSolver` are exported in the main module.
public AbstractSolverMethod
