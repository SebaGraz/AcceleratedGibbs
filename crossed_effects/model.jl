"""
GS, AG and NUTS on the crossed random-effects model of
Papaspiliopoulos, Roberts & Zanella, "Scalable inference for crossed random
effects models" (arXiv:1803.09460, Biometrika 2020), eq. (1), fitted to the
InstEval data as in their Section 6.2 (unknown precisions):

    y_n ~ N(a⁽⁰⁾ + Σ_k a⁽ᵏ⁾_{i_k(n)}, 1/τ₀),   a⁽ᵏ⁾_j ~ N(0, 1/τ_k),
    p(a⁽⁰⁾) ∝ 1,   p(τ_k^{-1/2}) ∝ 1  (k = 0, …, K),

with K = 5 factors (student s, lecturer d, studage, lectage, dept), of sizes
(2972, 1128, 4, 6, 14); `service` (two levels) is excluded as in the paper.

Full conditionals:

- a⁽ᵏ⁾_j | rest ~ N(m, 1/q), q = τ₀ n⁽ᵏ⁾_j + τ_k, m = a_j + (τ₀ Σ_{n∈j} r_n - τ_k a_j)/q,
  with the residual r = y - a⁽⁰⁾ - Σ_k a⁽ᵏ⁾ (for a⁽⁰⁾: q = τ₀ N, no prior term).
  The Gaussianizing map is affine, √q (a_j - m);
- τ₀ | a ~ Gamma((N - 1)/2, rate Σ r_n²/2), τ_k | a ~ Gamma((I_k - 1)/2, rate ‖a⁽ᵏ⁾‖²/2).
  The map Φ⁻¹ ∘ F_Gamma and its inverse are evaluated in log space.

The coordinate updates (`GS()`, `AG(h, γ)`, `gauss_update`, `gamma_update`) are
those of `src/coordinate_updates.jl`.

Scan. GS and AG use the forward–backward scan over
(τ₀, …, τ_K, a⁽⁰⁾, a⁽¹⁾, …, a⁽ᴷ⁾). Levels of one factor are conditionally
independent, and so are the τ's given a, so consecutive visits merge and one
sweep is

    τ-pass (step h),  a⁽⁰⁾, a⁽¹⁾, …, a⁽ᴷ⁻¹⁾ (h/2),  a⁽ᴷ⁾ (h),  a⁽ᴷ⁻¹⁾, …, a⁽⁰⁾ (h/2),

the forward–backward sweep up to its first and last half step; GS draws every
coordinate from its full conditional. A factor pass reads the data twice (level sums of r, then r -= Δ), so a
sweep costs O((2K + 1) N) for both samplers.
"""
module CrossedModel

using CSV, DataFrames
using LinearAlgebra, Random, Statistics
using AcceleratedGibbs: GS, AG, gauss_update, gamma_update

const Sampler = Union{GS,AG}
const DATA = normpath(joinpath(@__DIR__, "..", "data", "insteval.csv"))
const FACTORS = [:s, :d, :studage, :lectage, :dept]

# ===========================================================================
# Problem
# ===========================================================================

struct CrossedProblem
    N::Int
    K::Int
    y::Vector{Float64}
    lev::Vector{Vector{Int32}}        # lev[k][n]: level of observation n in factor k
    I::Vector{Int}
    counts::Vector{Vector{Float64}}   # counts[k][j] = n⁽ᵏ⁾_j
    names::Vector{String}
end

function CrossedProblem(y::AbstractVector, factors::AbstractVector, names)
    lev = Vector{Int32}[]
    for f in factors
        codes = Dict(v => Int32(i) for (i, v) in enumerate(sort(unique(f))))
        push!(lev, [codes[v] for v in f])
    end
    I = [Int(maximum(l)) for l in lev]
    counts = [Float64.(counts_of(l, Ik)) for (l, Ik) in zip(lev, I)]
    return CrossedProblem(length(y), length(lev), Float64.(y), lev, I, counts,
                          string.(names))
end
counts_of(l, I) = (c = zeros(Int, I); foreach(j -> c[j] += 1, l); c)

"""InstEval with the five factors of Section 6.2 of arXiv:1803.09460."""
function load_insteval()
    df = CSV.read(DATA, DataFrame; select = vcat(FACTORS, :y))
    dropmissing!(df)
    return CrossedProblem(df.y, [df[!, f] for f in FACTORS], FACTORS)
end

# ===========================================================================
# State and sweep
# ===========================================================================

mutable struct CrossedState
    a0::Float64
    a::Vector{Vector{Float64}}
    τ0::Float64
    τ::Vector{Float64}
    r::Vector{Float64}                # y - a⁽⁰⁾ - Σ_k a⁽ᵏ⁾
    va0::Float64
    va::Vector{Vector{Float64}}
    vτ::Vector{Float64}               # velocities of τ₀, τ₁, …, τ_K
    work::Vector{Float64}
end

function CrossedState(P::CrossedProblem, a0, a, τ0, τ, rng::AbstractRNG)
    st = CrossedState(a0, deepcopy(a), τ0, copy(τ), similar(P.y), randn(rng),
                      [randn(rng, Ik) for Ik in P.I], randn(rng, P.K + 1),
                      zeros(maximum(P.I)))
    return refresh!(st, P)
end

"""Cold start: a⁽⁰⁾ = ȳ, a⁽ᵏ⁾_j ~ N(0, 0.1²) (a⁽ᵏ⁾ = 0 would give τ_k = ∞), τ = 1."""
cold_state(P::CrossedProblem, rng::AbstractRNG) =
    CrossedState(P, mean(P.y), [0.1 .* randn(rng, Ik) for Ik in P.I], 1.0, ones(P.K), rng)

"""
Start out of stationarity (trace figure of the paper): a⁽⁰⁾ = ȳ, a⁽ᵏ⁾_j ~ N(0, 1) (the
prior of the effects given τ_k = 1), τ_k = 1 for the factors and τ₀ the inverse of the
mean squared residual at these values (with τ₀ = 1, far in the upper tail of its full
conditional, the first steps of AG can overflow).
"""
function far_state(P::CrossedProblem, rng::AbstractRNG)
    st = CrossedState(P, mean(P.y), [randn(rng, Ik) for Ik in P.I], 1.0, ones(P.K), rng)
    st.τ0 = (P.N - 1) / sum(abs2, st.r)
    return st
end

"""Recompute the residual from scratch."""
function refresh!(st::CrossedState, P::CrossedProblem)
    st.r .= P.y .- st.a0
    for k in 1:P.K
        a, l = st.a[k], P.lev[k]
        @inbounds @simd for n in eachindex(st.r)
            st.r[n] -= a[l[n]]
        end
    end
    return st
end

function τ_pass!(st::CrossedState, P::CrossedProblem, S::Sampler, rng)
    rss = sum(abs2, st.r)
    st.τ0, st.vτ[1] = gamma_update(st.τ0, (P.N - 1) / 2, 2 / rss, st.vτ[1], S, rng)
    for k in 1:P.K
        st.τ[k], st.vτ[k + 1] = gamma_update(st.τ[k], (P.I[k] - 1) / 2,
                                             2 / sum(abs2, st.a[k]), st.vτ[k + 1], S, rng)
    end
    return st
end

function a0_update!(st::CrossedState, P::CrossedProblem, S::Sampler, coef, rng)
    q = st.τ0 * P.N
    m = st.a0 + sum(st.r) / P.N
    new, st.va0 = gauss_update(st.a0, m, q, st.va0, S, coef, rng)
    Δ = new - st.a0
    st.a0 = new
    st.r .-= Δ
    return st
end

"""Update every level of factor k (they are conditionally independent)."""
function factor_pass!(st::CrossedState, P::CrossedProblem, k::Int, S::Sampler, coef, rng)
    a, v, l, c, I = st.a[k], st.va[k], P.lev[k], P.counts[k], P.I[k]
    sums = view(st.work, 1:I)
    fill!(sums, 0.0)
    @inbounds for n in eachindex(st.r)
        sums[l[n]] += st.r[n]
    end
    τ0, τk = st.τ0, st.τ[k]
    @inbounds for j in 1:I
        q = τ0 * c[j] + τk
        m = a[j] + (τ0 * sums[j] - τk * a[j]) / q
        new, v[j] = gauss_update(a[j], m, q, v[j], S, coef, rng)
        sums[j] = new - a[j]                          # Δ_j
        a[j] = new
    end
    @inbounds @simd for n in eachindex(st.r)
        st.r[n] -= sums[l[n]]
    end
    return st
end

"""One forward–backward sweep (see the module docstring)."""
function sweep!(st::CrossedState, P::CrossedProblem, S::Sampler, rng)
    half = S isa AG ? S.half : nothing
    full = S isa AG ? S.full : nothing
    τ_pass!(st, P, S, rng)
    a0_update!(st, P, S, half, rng)
    for k in 1:(P.K - 1)
        factor_pass!(st, P, k, S, half, rng)
    end
    factor_pass!(st, P, P.K, S, full, rng)
    for k in (P.K - 1):-1:1
        factor_pass!(st, P, k, S, half, rng)
    end
    a0_update!(st, P, S, half, rng)
    return st
end

"""Monitored quantities of Table 1 of arXiv:1803.09460: (a⁽⁰⁾, ā⁽¹⁾, …, ā⁽ᴷ⁾, σ₀, …, σ_K)."""
monitor_names(P::CrossedProblem) =
    vcat("a0", ["abar$k" for k in 1:P.K], ["sigma$k" for k in 0:P.K])
monitor(st::CrossedState) =
    vcat(st.a0, mean.(st.a), 1 / sqrt(st.τ0), 1 ./ sqrt.(st.τ))

# ===========================================================================
# Joint posterior in x = (a⁽⁰⁾, a⁽¹⁾, …, a⁽ᴷ⁾, log σ₀, …, log σ_K) (NUTS baseline)
# ===========================================================================

nuts_dim(P::CrossedProblem) = 1 + sum(P.I) + P.K + 1
nuts_position(st::CrossedState) =
    vcat(st.a0, st.a..., -0.5 * log(st.τ0), -0.5 .* log.(st.τ))

"""
    logpost_grad(P, x, r) -> (log π(x | y), ∇log π(x | y))

Log posterior of the model in the module docstring with ψ_k = log σ_k
(Jacobian included: p(σ_k) ∝ 1 gives p(ψ_k) ∝ e^{ψ_k}), centred
parametrisation of the levels. `r` is an N-vector work buffer (the residual);
the gradient is a new vector. One evaluation reads the data 2K times.
"""
function logpost_grad(P::CrossedProblem, x::AbstractVector, r::Vector{Float64})
    K = P.K
    nψ = length(x) - K                                 # index of ψ₀
    r .= P.y .- x[1]
    off = 1
    for k in 1:K
        l = P.lev[k]
        @inbounds @simd for n in eachindex(r)
            r[n] -= x[off + l[n]]
        end
        off += P.I[k]
    end
    g = zeros(length(x))
    τ0 = exp(-2x[nψ])
    rss = sum(abs2, r)
    g[1] = τ0 * sum(r)
    lp = -(P.N - 1) * x[nψ] - τ0 * rss / 2
    g[nψ] = -(P.N - 1) + τ0 * rss
    off = 1
    for k in 1:K
        l, idx = P.lev[k], (off + 1):(off + P.I[k])
        gk, ak = view(g, idx), view(x, idx)
        @inbounds for n in eachindex(r)
            gk[l[n]] += r[n]
        end
        τk = exp(-2x[nψ + k])
        s2 = sum(abs2, ak)
        gk .= τ0 .* gk .- τk .* ak
        lp += -(P.I[k] - 1) * x[nψ + k] - τk * s2 / 2
        g[nψ + k] = -(P.I[k] - 1) + τk * s2
        off += P.I[k]
    end
    return lp, g
end

"""`f(x) -> (log π, ∇)` with its own work buffer, for `NUTSBaseline.Target`."""
function logpost_grad_closure(P::CrossedProblem)
    r = zeros(P.N)
    return x -> logpost_grad(P, x, r)
end

"""
Inverse of the diagonal of the negative Hessian at x (the conditional
variances used by Gibbs, and 1/(2τ_k‖a⁽ᵏ⁾‖²) for ψ_k): initial NUTS metric.
"""
function nuts_jacobi_minv(P::CrossedProblem, x::AbstractVector)
    K = P.K
    nψ = length(x) - K
    _, g = logpost_grad(P, x, zeros(P.N))
    τ0 = exp(-2x[nψ])
    minv = zeros(length(x))
    minv[1] = 1 / (τ0 * P.N)
    off = 1
    for k in 1:K
        τk = exp(-2x[nψ + k])
        minv[(off + 1):(off + P.I[k])] .= 1 ./ (τ0 .* P.counts[k] .+ τk)
        minv[nψ + k] = 1 / (2 * (g[nψ + k] + P.I[k] - 1))     # 1/(2τ_k‖a⁽ᵏ⁾‖²)
        off += P.I[k]
    end
    minv[nψ] = 1 / (2 * (g[nψ] + P.N - 1))                     # 1/(2τ₀ RSS)
    return minv
end

"""Monitored quantities of `monitor` from the NUTS position x."""
function nuts_monitor(P::CrossedProblem, x::AbstractVector)
    nψ = length(x) - P.K
    out = zeros(2P.K + 2)
    out[1] = x[1]
    off = 1
    for k in 1:P.K
        out[1 + k] = mean(view(x, (off + 1):(off + P.I[k])))
        off += P.I[k]
    end
    out[(P.K + 2):end] .= exp.(view(x, nψ:length(x)))
    return out
end

end # module
