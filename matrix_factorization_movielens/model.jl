"""
GS, AG and NUTS on a Bayesian matrix factorisation of the
MovieLens 32M ratings (Salakhutdinov & Mnih 2008, with user and movie biases):

    y_n ~ N(μ + a_u + b_m + U_uᵀV_m, 1/τ₀),   u = u(n), m = m(n),
    a_u ~ N(0, 1/τ_a),  b_m ~ N(0, 1/τ_b),  U_u, V_m ~ N(0, τ_F⁻¹ I_K),
    p(μ) ∝ 1,   p(τ^{-1/2}) ∝ 1  (τ = τ₀, τ_a, τ_b, τ_F).

U and V share one precision: with separate ones and flat priors on their
standard deviations the posterior would be improper along U → cU, V → V/c.
The posterior is invariant under U → UR, V → VR for orthogonal R, so only
rotation-invariant quantities are monitored.

Full conditionals. With θ_u = (a_u, U_u) and x̃_m = (1, V_m), the user blocks
are conditionally independent Bayesian linear regressions with precision
Q_u = τ₀ Σ_{n∈u} x̃_m x̃_mᵀ + diag(τ_a, τ_F I_K) and Q_u E[θ_u | rest] = τ₀ Σ_{n∈u} z_n x̃_m,
z_n = y_n - μ - b_m, and symmetrically for the movie blocks φ_m = (b_m, V_m)
with x̃_u = (1, U_u) and prior diag(τ_b, τ_F I_K). Both samplers update the
scalar coordinates of a block one at a time (no Cholesky factorisation):
θ_{u,i} | rest ~ N(θ_{u,i} + (τ₀ Σ z x̃ - Q_uθ_u)_i / (Q_u)_{ii}, 1/(Q_u)_{ii}),
with the affine Gaussianizing map. Further,
μ | rest ~ N(μ + Σ_n r_n/N, 1/(τ₀N)) and the τ's have Gamma conditionals,
τ_F ~ Gamma((K(U+M) - 1)/2, (‖U‖² + ‖V‖²)/2).

Scan. The forward–backward scan over the coordinates
(τ, user coordinates, μ, movie coordinates). Blocks of one side are
conditionally independent, so with merged half steps one sweep is

    τ-pass (h),  users: coordinates 1, …, K+1 (h/2),  μ (h/2),
    movies: 1, …, K (h/2), K+1 (h), K, …, 1 (h/2),  μ (h/2),  users: K+1, …, 1 (h/2);

GS draws every coordinate from its full conditional. A block pass reads the ratings once, accumulating the Gram
matrix of each block (from which all its coordinate conditionals follow), and
returns the RSS and the sum of the residuals at the new blocks, which the μ-
and τ-updates use: a sweep reads the ratings three times and costs
O(N(K+1)(K+2)/2) per pass.

The coordinate updates (`GS()`, `AG(h, γ)`, `gauss_update`, `gamma_update`) are
those of `src/coordinate_updates.jl`.
"""
module MovieLensModel

using CSV
using LinearAlgebra, Random, Serialization, StaticArrays, Statistics
using AcceleratedGibbs: GS, AG, gauss_update, gamma_update

const Sampler = Union{GS,AG}
# MovieLens 32M (https://grouplens.org/datasets/movielens/32m/), unzipped in data/MovieLens.
const DATA_DIR = normpath(joinpath(@__DIR__, "..", "data", "MovieLens", "ml-32m"))
const CACHE = normpath(joinpath(@__DIR__, "..", "data", "MovieLens", "ml-32m-ratings.jls"))

"""
(user, movie, rating) columns of `ratings.csv`, sorted by user as in the file;
cached in binary form after the first read (the CSV has 3.2·10⁷ rows).
"""
function load_ratings()
    isfile(CACHE) && return deserialize(CACHE)
    isfile(joinpath(DATA_DIR, "ratings.csv")) ||
        error("MovieLens 32M not found: download ml-32m.zip from https://grouplens.org/datasets/movielens/32m/ " *
              "and unzip it in data/MovieLens, so that $(joinpath(DATA_DIR, "ratings.csv")) exists (see the README)")
    f = CSV.File(joinpath(DATA_DIR, "ratings.csv"); select = [:userId, :movieId, :rating],
                 types = Dict(:userId => Int32, :movieId => Int32, :rating => Float32))
    raw = (user = Vector{Int32}(f.userId), movie = Vector{Int32}(f.movieId),
           rating = Vector{Float32}(f.rating))
    issorted(raw.user) || error("ratings.csv is expected to be sorted by userId")
    serialize(CACHE, raw)
    return raw
end

counts_of(l, I) = (c = zeros(Int, I); foreach(j -> c[j] += 1, l); c)

# ===========================================================================
# Data
# ===========================================================================

"""Ratings in user order and in movie order; `D = K + 1` is the block size."""
struct MFProblem{D}
    N::Int
    U::Int
    M::Int
    uptr::Vector{Int}           # ratings of user u: uptr[u]:(uptr[u+1]-1), user order
    umov::Vector{Int32}         # movie of each rating, user order
    yu::Vector{Float32}         # rating, user order
    mptr::Vector{Int}           # ratings of movie m, movie order
    musr::Vector{Int32}         # user of each rating, movie order
    ym::Vector{Float32}         # rating, movie order
    nu::Vector{Float64}
    nm::Vector{Float64}
end
rank(::MFProblem{D}) where {D} = D - 1

"""
    MFProblem(raw, K; frac = 1.0, seed = 1)

The rank-`K` problem on the ratings `raw` (`load_ratings`). The paper uses the whole data;
`frac < 1` keeps a random fraction of the movies with all their ratings, drawn with
`Xoshiro(seed)` (quick tests: the ratings per movie, hence the conditioning of the
problem, stay about the same). The users and movies left with at least one rating are
relabelled 1:U and 1:M.
"""
function MFProblem(raw, K::Int; frac::Real = 1.0, seed::Integer = 1)
    rng = Xoshiro(seed)
    random_part(ids) = Set(shuffle(rng, ids)[1:round(Int, frac * length(ids))])
    sel = frac >= 1 ? collect(eachindex(raw.user)) :
          findall(in(random_part(unique(raw.movie))), raw.movie)
    isempty(sel) && error("no rating left with frac = $frac")
    user, movie, y = raw.user[sel], raw.movie[sel], raw.rating[sel]
    ucode = Dict(v => Int32(i) for (i, v) in enumerate(sort(unique(user))))
    mcode = Dict(v => Int32(i) for (i, v) in enumerate(sort(unique(movie))))
    u = Int32[ucode[v] for v in user]
    m = Int32[mcode[v] for v in movie]
    issorted(u) || error("ratings must be grouped by user")
    N, U, M = length(y), length(ucode), length(mcode)
    nu = Float64.(counts_of(u, U))
    nm = Float64.(counts_of(m, M))
    perm = sortperm(m; alg = Base.Sort.DEFAULT_STABLE)
    return MFProblem{K + 1}(N, U, M, vcat(1, 1 .+ cumsum(Int.(nu))), m, Float32.(y),
                            vcat(1, 1 .+ cumsum(Int.(nm))), u[perm], Float32.(y[perm]), nu, nm)
end

load_movielens_mf(K::Int; frac = 1.0, seed = 1) = MFProblem(load_ratings(), K; frac, seed)

# ===========================================================================
# State
# ===========================================================================

mutable struct MFState
    μ::Float64
    A::Matrix{Float64}          # (K+1) × U: column u = (a_u, U_u)
    B::Matrix{Float64}          # (K+1) × M: column m = (b_m, V_m)
    τ0::Float64
    τa::Float64
    τb::Float64
    τF::Float64
    rss::Float64                # Σ_n r_n², r = y - μ - a - b - UᵀV, kept by the block passes
    rsum::Float64               # Σ_n r_n
    vμ::Float64                 # velocities (AG)
    vA::Matrix{Float64}
    vB::Matrix{Float64}
    vτ::Vector{Float64}
end

function MFState(P::MFProblem{D}, μ, A, B, τ, rng::AbstractRNG) where {D}
    st = MFState(μ, copy(A), copy(B), τ..., NaN, NaN, randn(rng), randn(rng, D, P.U),
                 randn(rng, D, P.M), randn(rng, 4))
    return refresh!(st, P)
end

"""Cold start: μ = ȳ, biases and factors ~ N(0, 0.1²), τ = 1."""
cold_state(P::MFProblem{D}, rng::AbstractRNG) where {D} =
    MFState(P, mean(P.yu), 0.1 .* randn(rng, D, P.U), 0.1 .* randn(rng, D, P.M),
            (1.0, 1.0, 1.0, 1.0), rng)

"""Recompute the RSS and the sum of the residuals (a user pass without updates)."""
refresh!(st::MFState, P::MFProblem) =
    (block_pass!(st, P, :users, GS(), :forward, nothing, nothing, nothing; update = false); st)

# ===========================================================================
# Updates
# ===========================================================================

"""(1, x[2:end]) of a block column: the regressors of the other side."""
@inline function regressor(X::AbstractMatrix{Float64}, j::Integer, ::Val{D}) where {D}
    return SVector{D,Float64}(ntuple(i -> i == 1 ? 1.0 : @inbounds(X[i, j]), Val(D)))
end
@inline column(X::AbstractMatrix{Float64}, j::Integer, ::Val{D}) where {D} =
    SVector{D,Float64}(ntuple(i -> @inbounds(X[i, j]), Val(D)))

"""
One coordinate of a block with Gaussian conditional given the others:
θ_i | θ_{-i} ~ N(θ_i + (b - Qθ)_i / Q_ii, 1/Q_ii), Q the precision and Qθ = b
the mean equation of the block.
"""
@inline function coordinate_update!(t::MVector, Q::SMatrix, b::SVector, i::Int, V, j::Int,
                                    S::Sampler, coef, rng)
    q = Q[i, i]
    m = t[i] + (b[i] - dot(Q[:, i], t)) / q
    @inbounds t[i], V[i, j] = gauss_update(t[i], m, q, V[i, j], S, coef, rng)
    return t
end

"""
    block_pass!(st, P, side, S, order, half, full, rng; update = true)

Updates every user block θ_u = (a_u, U_u) (`side = :users`) or every movie
block (`:movies`) given the other side, coordinate by coordinate, in one pass
over the ratings in that order: the pass accumulates the Gram matrix of each
block, from which the scalar conditionals of its coordinates follow without
reading the ratings again. `order` is `:forward` (coordinates 1, …, K+1 with
step `half`), `:backward` (K+1, …, 1) or `:palindrome` (1, …, K with `half`,
K+1 with `full`, K, …, 1 with `half`). Sets `st.rss` and `st.rsum` at the new
blocks; with `update = false` only these are computed.
"""
function block_pass!(st::MFState, P::MFProblem{D}, side::Symbol, S::Sampler, order::Symbol,
                     half, full, rng; update::Bool = true) where {D}
    users = side === :users
    X, O = users ? (st.A, st.B) : (st.B, st.A)                # updated, other side
    V = users ? st.vA : st.vB
    ptr, idx, y = users ? (P.uptr, P.umov, P.yu) : (P.mptr, P.musr, P.ym)
    nblocks = users ? P.U : P.M
    τ0, μ = st.τ0, st.μ
    prior = SVector{D,Float64}(ntuple(i -> i == 1 ? (users ? st.τa : st.τb) : st.τF, Val(D)))
    rss = 0.0
    rsum = 0.0
    @inbounds for j in 1:nblocks
        G = zero(SMatrix{D,D,Float64})
        g = zero(SVector{D,Float64})
        szz = 0.0
        for n in ptr[j]:(ptr[j + 1] - 1)
            o = idx[n]
            x = regressor(O, o, Val(D))
            z = y[n] - μ - O[1, o]
            G += x * x'
            g += z * x
            szz += z * z
        end
        θ = column(X, j, Val(D))
        if update
            Q = τ0 * G + Diagonal(prior)
            b = τ0 * g
            t = MVector(θ)
            if order === :forward
                for i in 1:D
                    coordinate_update!(t, Q, b, i, V, j, S, half, rng)
                end
            elseif order === :backward
                for i in D:-1:1
                    coordinate_update!(t, Q, b, i, V, j, S, half, rng)
                end
            else
                for i in 1:(D - 1)
                    coordinate_update!(t, Q, b, i, V, j, S, half, rng)
                end
                coordinate_update!(t, Q, b, D, V, j, S, full, rng)
                for i in (D - 1):-1:1
                    coordinate_update!(t, Q, b, i, V, j, S, half, rng)
                end
            end
            θ = SVector(t)
            for i in 1:D
                X[i, j] = θ[i]
            end
        end
        rss += szz - 2 * dot(θ, g) + dot(θ, G * θ)
        rsum += g[1] - dot(θ, G[:, 1])                        # Σ z - θᵀ Σ x̃
    end
    st.rss, st.rsum = rss, rsum
    return st
end

function μ_update!(st::MFState, P::MFProblem, S::Sampler, coef, rng)
    new, st.vμ = gauss_update(st.μ, st.μ + st.rsum / P.N, st.τ0 * P.N, st.vμ, S, coef, rng)
    Δ = new - st.μ
    st.μ = new
    st.rss += -2Δ * st.rsum + P.N * Δ^2
    st.rsum -= P.N * Δ
    return st
end

sumsq_row1(X) = sum(abs2, view(X, 1, :))
sumsq_factors(X) = sum(abs2, X) - sumsq_row1(X)

function τ_pass!(st::MFState, P::MFProblem{D}, S::Sampler, rng) where {D}
    K = D - 1
    st.τ0, st.vτ[1] = gamma_update(st.τ0, (P.N - 1) / 2, 2 / st.rss, st.vτ[1], S, rng)
    st.τa, st.vτ[2] = gamma_update(st.τa, (P.U - 1) / 2, 2 / sumsq_row1(st.A), st.vτ[2], S, rng)
    st.τb, st.vτ[3] = gamma_update(st.τb, (P.M - 1) / 2, 2 / sumsq_row1(st.B), st.vτ[3], S, rng)
    st.τF, st.vτ[4] = gamma_update(st.τF, (K * (P.U + P.M) - 1) / 2,
                                   2 / (sumsq_factors(st.A) + sumsq_factors(st.B)), st.vτ[4],
                                   S, rng)
    return st
end

"""One forward–backward sweep (see the module docstring)."""
function sweep!(st::MFState, P::MFProblem, S::Sampler, rng)
    half = S isa AG ? S.half : nothing
    full = S isa AG ? S.full : nothing
    τ_pass!(st, P, S, rng)
    block_pass!(st, P, :users, S, :forward, half, full, rng)
    μ_update!(st, P, S, half, rng)
    block_pass!(st, P, :movies, S, :palindrome, half, full, rng)
    μ_update!(st, P, S, half, rng)
    block_pass!(st, P, :users, S, :backward, half, full, rng)
    return st
end

# ===========================================================================
# Monitoring
# ===========================================================================

"""
Rotation-invariant monitored quantities: μ, ā, b̄, ū·v̄ (the part of UᵀV
that acts as a global intercept), the root mean square of UVᵀ over all
user-movie pairs, σ₀, σ_a, σ_b, σ_F.
"""
const MONITOR_NAMES = ["mu", "abar", "bbar", "uvbar", "uv_rms", "sigma0", "sigma_a",
                       "sigma_b", "sigma_F"]

function monitor_values(μ, A::AbstractMatrix, B::AbstractMatrix, τ0, τa, τb, τF)
    Uf, Vf = view(A, 2:size(A, 1), :), view(B, 2:size(B, 1), :)
    uv = dot(vec(mean(Uf; dims = 2)), vec(mean(Vf; dims = 2)))
    rms = sqrt(max(tr((Uf * Uf') * (Vf * Vf')), 0.0) / (size(A, 2) * size(B, 2)))
    return [μ, mean(view(A, 1, :)), mean(view(B, 1, :)), uv, rms,
            1 / sqrt(τ0), 1 / sqrt(τa), 1 / sqrt(τb), 1 / sqrt(τF)]
end
monitor(st::MFState) = monitor_values(st.μ, st.A, st.B, st.τ0, st.τa, st.τb, st.τF)

# ===========================================================================
# Joint posterior in x = (μ, vec A, vec B, log σ₀, log σ_a, log σ_b, log σ_F) (NUTS baseline)
# ===========================================================================

nuts_dim(P::MFProblem{D}) where {D} = 1 + D * (P.U + P.M) + 4
nuts_position(st::MFState) =
    vcat(st.μ, vec(st.A), vec(st.B), -0.5 .* log.([st.τ0, st.τa, st.τb, st.τF]))

"""Views of x as (μ, A, B, ψ)."""
function unpack(P::MFProblem{D}, x::AbstractVector) where {D}
    nA, nB = D * P.U, D * P.M
    return x[1], reshape(view(x, 2:(1 + nA)), D, P.U),
           reshape(view(x, (2 + nA):(1 + nA + nB)), D, P.M), view(x, (2 + nA + nB):length(x))
end

"""
    logpost_grad(P, x) -> (log π(x | y), ∇log π(x | y))

Log posterior with ψ = log σ (Jacobian included). One pass over the ratings
in user order; the movie gradients are accumulated by scattering.
"""
function logpost_grad(P::MFProblem{D}, x::AbstractVector) where {D}
    K = D - 1
    μ, A, B, ψ = unpack(P, x)
    τ0, τa, τb, τF = exp(-2ψ[1]), exp(-2ψ[2]), exp(-2ψ[3]), exp(-2ψ[4])
    g = zeros(length(x))
    _, gA, gB, gψ = unpack(P, g)
    Am, Bm = Matrix(A), Matrix(B)                     # contiguous copies for the static loads
    gBm = zeros(D, P.M)
    rss = 0.0
    rsum = 0.0
    @inbounds for u in 1:P.U
        θ = column(Am, u, Val(D))
        θ1 = setindex(θ, 1.0, 1)                          # (1, U_u)
        gu = zero(SVector{D,Float64})
        for n in P.uptr[u]:(P.uptr[u + 1] - 1)
            m = P.umov[n]
            φ = column(Bm, m, Val(D))
            φ1 = setindex(φ, 1.0, 1)                      # (1, V_m)
            r = P.yu[n] - μ - θ[1] - φ[1] - (dot(θ, φ) - θ[1] * φ[1])
            rss += r * r
            rsum += r
            gu += r * φ1
            for i in 1:D
                gBm[i, m] += r * θ1[i]
            end
        end
        for i in 1:D
            gA[i, u] = τ0 * gu[i] - (i == 1 ? τa : τF) * θ[i]
        end
    end
    @inbounds for m in 1:P.M, i in 1:D
        gB[i, m] = τ0 * gBm[i, m] - (i == 1 ? τb : τF) * Bm[i, m]
    end
    g[1] = τ0 * rsum
    sa, sb = sumsq_row1(Am), sumsq_row1(Bm)
    sF = sumsq_factors(Am) + sumsq_factors(Bm)
    nF = K * (P.U + P.M)
    lp = -(P.N - 1) * ψ[1] - τ0 * rss / 2 - (P.U - 1) * ψ[2] - τa * sa / 2 -
         (P.M - 1) * ψ[3] - τb * sb / 2 - (nF - 1) * ψ[4] - τF * sF / 2
    gψ[1] = -(P.N - 1) + τ0 * rss
    gψ[2] = -(P.U - 1) + τa * sa
    gψ[3] = -(P.M - 1) + τb * sb
    gψ[4] = -(nF - 1) + τF * sF
    return lp, g
end

logpost_grad_closure(P::MFProblem) = x -> logpost_grad(P, x)

"""
Inverse of the diagonal of the block precisions Q_u, Q_m of the Gibbs
conditionals (and 1/(τ₀N) for μ, 1/(2τ‖·‖²) for ψ): initial NUTS metric.
"""
function nuts_jacobi_minv(P::MFProblem{D}, x::AbstractVector) where {D}
    _, A, B, ψ = unpack(P, x)
    τ = exp.(-2 .* ψ)
    _, g = logpost_grad(P, x)
    Am, Bm = Matrix(A), Matrix(B)
    dA, dB = zeros(D, P.U), zeros(D, P.M)
    @inbounds for u in 1:P.U, n in P.uptr[u]:(P.uptr[u + 1] - 1)
        m = P.umov[n]
        for i in 1:D
            dA[i, u] += i == 1 ? 1.0 : Bm[i, m]^2
            dB[i, m] += i == 1 ? 1.0 : Am[i, u]^2
        end
    end
    pA = [i == 1 ? τ[2] : τ[4] for i in 1:D]
    pB = [i == 1 ? τ[3] : τ[4] for i in 1:D]
    nψ = [P.N - 1, P.U - 1, P.M - 1, (D - 1) * (P.U + P.M) - 1]
    return vcat(1 / (τ[1] * P.N), vec(1 ./ (τ[1] .* dA .+ pA)), vec(1 ./ (τ[1] .* dB .+ pB)),
                1 ./ (2 .* (g[(end - 3):end] .+ nψ)))
end

nuts_monitor(P::MFProblem, x::AbstractVector) =
    (v = unpack(P, x); monitor_values(v[1], v[2], v[3], exp.(-2 .* v[4])...))

end # module
