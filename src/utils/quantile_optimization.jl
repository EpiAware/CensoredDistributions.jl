@doc "
Internal utilities for quantile computation shared across censored distributions.

Provides common root-finding logic for computing quantiles when analytical
solutions are not available.
"

@doc "

Internal function for numerical quantile computation.

Solves the equation `cdf(d, q) - p = 0` by bracketing and bisection.
This is shared logic used by both `PrimaryCensored` and `IntervalCensored`
quantile functions.

# Arguments
- `d`: The distribution for which to compute the quantile
- `p`: The probability value in `[0, 1]`

# Keyword Arguments
- `initial_guess_fn`: Function that takes `(d, p)` and returns initial guess
  vector. If `nothing`, uses `quantile(get_dist(d), p)` as scalar initial guess.
- `result_postprocess_fn`: Function to post-process the optimization result.
  Defaults to identity (no post-processing).
- `check_nan`: If `true`, explicitly check for NaN input values.

# Returns
The quantile value after optimization and post-processing.

# Implementation Details
- Validates that p ∈ `[0, 1]` (with optional NaN checking)
- Handles boundary cases p=0 (minimum) and p=1 (maximum) analytically
- Brackets the root of `cdf(d, q) - p` starting from the initial guess, within the support
- Bisects the bracket to floating-point resolution
- Applies post-processing to the result

# Type Stability
This function is designed to maintain type stability when the initial guess
function and post-processing function are type-stable.
"
function _quantile_optimization(d, p::Real;
        initial_guess_fn = nothing,
        result_postprocess_fn = identity,
        check_nan::Bool = false)
    # Handle NaN input if requested
    if check_nan && isnan(p)
        throw(ArgumentError("p must be in [0, 1], got NaN"))
    end

    # Validate p is in [0, 1]
    if p < 0.0 || p > 1.0
        throw(ArgumentError("p must be in [0, 1]"))
    end

    # Handle boundary cases analytically
    if p == 0.0
        return minimum(d)
    elseif p == 1.0
        return maximum(d)
    end

    x0 = if initial_guess_fn === nothing
        float(_initial_quantile(get_dist(d), p))
    else
        float(first(initial_guess_fn(d, p)))
    end
    return result_postprocess_fn(_bracketed_quantile(d, p, x0))
end

# Smallest `x` (to within floating-point resolution) with `cdf(d, x) >= p`,
# found by expanding a bracket around `x0` and then bisecting. The upper end of
# the bracket is returned, which gives the point right of the jump for
# step-function CDFs.
function _bracketed_quantile(d, p::Real, x0::Real)
    lo_support = float(minimum(d))
    hi_support = float(maximum(d))
    x = isfinite(x0) ? clamp(float(x0), lo_support, hi_support) : zero(float(x0))
    if !isfinite(x)
        x = isfinite(lo_support) ? lo_support :
            (isfinite(hi_support) ? hi_support : 0.0)
    end

    if cdf(d, x) >= p
        b = x
        a = lo_support
        if !isfinite(a)
            step = max(one(x), abs(x))
            a = x - step
            n = 0
            while cdf(d, a) >= p
                b = a
                step *= 2
                a = x - step
                n += 1
                n > 1100 && error("Failed to bracket quantile for p = $p")
            end
        elseif cdf(d, a) >= p
            return a
        end
    else
        a = x
        b = hi_support
        if !isfinite(b)
            step = max(one(x), abs(x))
            b = x + step
            n = 0
            while cdf(d, b) < p
                a = b
                step *= 2
                b = x + step
                n += 1
                n > 1100 && error("Failed to bracket quantile for p = $p")
            end
        end
    end

    for _ in 1:200
        mid = a + (b - a) / 2
        (mid <= a || mid >= b) && break
        if cdf(d, mid) >= p
            b = mid
        else
            a = mid
        end
    end
    return b
end
