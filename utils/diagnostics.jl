# ===========================================================================
# Convergence and efficiency diagnostics used by the scripts.
#
#   overlapping_batch_means_ess   ESS by overlapping batch means; the integrated
#                                 autocorrelation time (IACT) is N/ESS
#   batch_means_ess               the same for several chains of one quantity; with
#                                 `ranked = true` (rank-normalised draws) it is the
#                                 ESS of the applications with real data
#   rhat                          rank-normalised split R̂ of Vehtari, Gelman, Simpson,
#                                 Carpenter & Bürkner (2021)
#   rhat_grid, rhat_running, first_rhat_below
#                                 R̂(n) of the chains run up to n (first half discarded)
#                                 and the first n at which it is below a threshold: the
#                                 convergence time î of the paper
#   loglog_slope                  least-squares slope of log y on log x
#   whitened_ar_matrix            Σ^{-1/2} A Σ^{1/2} for a Gaussian autoregression
# ===========================================================================

using LinearAlgebra, Statistics
using StatsFuns: norminvcdf

# ---------------------------------------------------------------------------
# Overlapping batch means
# ---------------------------------------------------------------------------

"""
    overlapping_batch_means_ess(samples; batch_length=round(Int, n^(2/3)))

Estimate ESS using the overlapping-batch-means estimate of the Markov-chain
long-run variance. Unlike an initial-positive-sequence autocorrelation rule,
this estimator does not require reversibility and does not discard negative
serial correlation. Consequently, antithetic behavior can correctly produce
an ESS larger than the number of saved draws.

The default batch length grows as `n^(2/3)`. Thus both the number and length of
batches grow with `n`, as required for a consistent long-run-variance estimate
under the usual Markov-chain CLT assumptions. Compared with `sqrt(n)`, the
more conservative exponent reduces truncation bias for the slowly mixing
large-κ chains in this experiment.
"""
function overlapping_batch_means_ess(
    samples::AbstractVector{<:Real};
    batch_length::Union{Nothing,Int} = nothing,
)
    n = length(samples)
    n >= 4 || throw(ArgumentError("at least four samples are required for ESS"))

    sample_variance = var(samples)
    isfinite(sample_variance) && sample_variance > 0.0 || return NaN

    long_run_variance = overlapping_batch_means_variance(samples; batch_length = batch_length)
    isnan(long_run_variance) && return NaN

    # Do not cap at n: negative correlation can make the ESS exceed n.
    return n * sample_variance / long_run_variance
end

"""
    overlapping_batch_means_variance(samples; batch_length=round(Int, n^(2/3)), center=mean(samples))

Overlapping-batch-means estimate of the long-run variance of a chain (the variance
of its mean times `n`): the rescaled mean squared deviation of the means of all the
windows of `batch_length` consecutive draws from `center`. NaN when it is not
finite and positive.
"""
function overlapping_batch_means_variance(
    samples::AbstractVector{<:Real};
    batch_length::Union{Nothing,Int} = nothing,
    center::Real = mean(samples),
)
    n = length(samples)
    n >= 4 || throw(ArgumentError("at least four samples are required for ESS"))

    b = isnothing(batch_length) ? round(Int, n^(2 / 3)) : batch_length
    b = max(2, min(b, n - 1))

    window_sum = sum(@view samples[1:b])
    squared_deviations = (window_sum / b - center)^2
    for first_index in 2:(n - b + 1)
        window_sum += samples[first_index + b - 1] - samples[first_index - 1]
        squared_deviations += (window_sum / b - center)^2
    end

    n_batches = n - b + 1
    long_run_variance =
        (n * b / ((n - b) * n_batches)) * squared_deviations
    return isfinite(long_run_variance) && long_run_variance > 0.0 ? long_run_variance : NaN
end

"""
    batch_means_ess(chains; ranked=false, batch_length=nothing)

ESS of several chains of one quantity (a vector of vectors, which may have
different lengths) by overlapping batch means:

    (total number of draws) × (variance of all the draws) / (long-run variance),

where the long-run variance is the average over the chains, weighted by their
lengths, of `overlapping_batch_means_variance` with the batch length `n^(2/3)` of
each chain. The windows of every chain are centred at the mean of all the draws,
so that chains with different means lower the ESS. With one chain this is
`overlapping_batch_means_ess`.

`ranked = true` first replaces the draws by their normal scores (`rank_normalize`
over all the chains together, as in Vehtari et al. 2021): the ESS
is then the same for any monotone transformation of the quantity, and it does not
need fourth moments. This is the ESS of the applications with real data, whose
variance parameters have heavy tails (the sample kurtosis of σ₃ in the crossed
model is in the thousands, and the ESS of its raw draws changes by a factor 5
from one chain to another).

No reversibility is assumed and there is no cap: AG is not reversible, and rules
that stop the sum of the autocorrelations at the first negative pair (Geyer's initial
sequences, used by the bulk ESS of Vehtari et al. 2021) do not hold for its chains.
"""
function batch_means_ess(
    chains::AbstractVector{<:AbstractVector{<:Real}};
    ranked::Bool = false,
    batch_length::Union{Nothing,Int} = nothing,
)
    total = sum(length, chains)
    draws = reduce(vcat, chains)
    if ranked
        draws = vec(rank_normalize(reshape(draws, :, 1)))
        last_index = cumsum(length.(chains))
        chains = [view(draws, (e - length(x) + 1):e) for (e, x) in zip(last_index, chains)]
    end
    variance = var(draws)
    isfinite(variance) && variance > 0.0 || return NaN
    center = mean(draws)
    long_run_variance = sum(
        length(x) * overlapping_batch_means_variance(x; batch_length = batch_length, center = center)
        for x in chains
    ) / total
    isnan(long_run_variance) && return NaN
    return total * variance / long_run_variance
end

"""
    overlapping_batch_means_ess(X; batch_length=nothing) -> Vector
    overlapping_batch_means_ess(X, direction; batch_length=nothing)

ESS of every column of a trace `X` (rows are draws), e.g. the output of `sample!`.
With `direction`, the ESS of the scalar trace `X * direction`.
"""
function overlapping_batch_means_ess(
    X::AbstractMatrix{<:Real};
    batch_length::Union{Nothing,Int} = nothing,
)
    return [overlapping_batch_means_ess(view(X, :, k); batch_length = batch_length)
            for k in axes(X, 2)]
end

function overlapping_batch_means_ess(
    X::AbstractMatrix{<:Real},
    direction::AbstractVector{<:Real};
    batch_length::Union{Nothing,Int} = nothing,
)
    return overlapping_batch_means_ess(X * direction; batch_length = batch_length)
end

"""Least-squares slope of log(y) on log(x)."""
loglog_slope(x, y) = cov(log.(x), log.(y)) / var(log.(x))

# ---------------------------------------------------------------------------
# Multi-chain ESS and R-hat (Vehtari, Gelman, Simpson, Carpenter & Bürkner 2021);
# the columns of `X` are the chains
# ---------------------------------------------------------------------------

"""Split each chain (column) in two halves."""
function split_chains(X::AbstractMatrix)
    n = size(X, 1) ÷ 2
    return hcat(X[1:n, :], X[(end - n + 1):end, :])
end

"""Rank-normalise all draws jointly (average ranks for ties)."""
function rank_normalize(X::AbstractMatrix)
    S = length(X)
    order = sortperm(vec(X))
    ranks = zeros(S)
    i = 1
    while i <= S
        j = i
        while j < S && X[order[j + 1]] == X[order[i]]
            j += 1
        end
        ranks[order[i:j]] .= (i + j) / 2
        i = j + 1
    end
    return reshape(norminvcdf.((ranks .- 3 / 8) ./ (S + 1 / 4)), size(X))
end

"""Rank-normalised split R-hat (maximum of bulk and folded-tail versions)."""
function rhat(X::AbstractMatrix)
    function rhat_basic(Y)
        n = size(Y, 1)
        W = mean(var(Y; dims = 1))
        B = n * var(vec(mean(Y; dims = 1)))
        return sqrt(((n - 1) / n * W + B / n) / W)
    end
    Y = split_chains(X)
    folded = abs.(Y .- median(Y))
    return max(rhat_basic(rank_normalize(Y)), rhat_basic(rank_normalize(folded)))
end

# Time at which parallel chains have converged. R̂(n) is the R-hat above of the
# chains run up to time n with the first half discarded: the draws with time in
# (n ÷ 2, n] of every chain. Time is the iteration (sweeps of GS and AG) or, for
# NUTS, the gradient evaluations spent so far.

"""Times n at which R̂(n) is evaluated: geometric from `first` with ratio `ratio`, ending at `M`."""
rhat_grid(M::Integer; first::Integer = 100, ratio::Real = 1.02) =
    M <= first ? [Int(M)] :
    unique(vcat([min(M, round(Int, first * ratio^k))
                 for k in 0:ceil(Int, log(M / first) / log(ratio))], M))

"""
    rhat_running(chains, times, j, n; min_draws = 8)

R̂(n) of column `j`, where `chains[c][i, j]` is the draw of chain c at time
`times[c][i]` (increasing in i): R-hat of the rows with time in (n ÷ 2, n], cut
to the chain that has the fewest. `Inf` (not converged) if a chain has fewer than
`min_draws` such rows or if R-hat is not finite (a chain at NaN, a constant column).
"""
function rhat_running(chains, times, j::Integer, n::Integer; min_draws::Integer = 8)
    lo = [searchsortedlast(t, n ÷ 2) + 1 for t in times]
    L = minimum(searchsortedlast(t, n) - l + 1 for (t, l) in zip(times, lo))
    L >= min_draws || return Inf
    r = rhat(reduce(hcat, [view(X, l:(l + L - 1), j) for (X, l) in zip(chains, lo)]))
    return isfinite(r) ? r : Inf
end

"""
    first_rhat_below(chains, times, thresholds; grid, min_draws = 8)

For every column (rows) and every threshold (columns), the first n of `grid` with
R̂(n) < threshold (`rhat_running`), or `nothing` if there is none. With one
threshold given as a number, a vector over the columns.
"""
function first_rhat_below(chains, times, thresholds::AbstractVector{<:Real}; grid,
                          min_draws::Integer = 8)
    out = Matrix{Union{Nothing,Int}}(nothing, size(first(chains), 2), length(thresholds))
    Threads.@threads :dynamic for j in axes(out, 1)
        for n in grid
            r = rhat_running(chains, times, j, n; min_draws)
            for (k, threshold) in enumerate(thresholds)
                out[j, k] === nothing && r < threshold && (out[j, k] = n)
            end
            any(isnothing, view(out, j, :)) || break
        end
    end
    return out
end
first_rhat_below(chains, times, threshold::Real; kwargs...) =
    vec(first_rhat_below(chains, times, [threshold]; kwargs...))

# ---------------------------------------------------------------------------
# Gaussian autoregressions
# ---------------------------------------------------------------------------

"""
    whitened_ar_matrix(A, Σ½)

`Ã = Σ^{-1/2} A Σ^{1/2}` for the stationary autoregression `Z⁺ = A Z + η` with stationary
covariance `Σ = Σ½²`. It has the spectrum of `A` and is symmetric for a reversible
sampler, which makes its numerical eigenvalues accurate.
"""
whitened_ar_matrix(A::AbstractMatrix, Σ½::AbstractMatrix) = Σ½ \ (A * Σ½)
