"""
GS and AG on a rank-one matrix factorization with simulated data (Model 3 of Ceriani,
Pandolfi & Zanella, arXiv:2410.08939, with latent dimension 1 and unit scale):

    y_n | u, v, τ₀ ~ N(u_{i[n]} v_{j[n]}, 1/τ₀),   u_i, v_j ~ N(0, 1),
    τ₀ ~ Gamma(c, scale d₀).

Full conditionals, with S_i = Σ_{n∈i} v_j², T_i = Σ_{n∈i} v_j y_n:

- u_i | rest ~ N(τ₀T_i/q, 1/q), q = 1 + τ₀S_i (and symmetrically for v_j):
  affine Gaussianizing map;
- τ₀ | rest ~ Gamma(c + N/2, scale (1/d₀ + RSS/2)⁻¹), RSS = Σy² - 2B + A, with
  A = Σ_n (u_i v_j)² and B = Σ_n u_i v_j y_n: the Gamma map Φ⁻¹ ∘ F.

Both samplers use the forward–backward scan over (τ₀, u, v) with merged half steps,

    τ₀ (h),  u (h/2),  v (h),  u (h/2);

in which GS draws every coordinate from its full conditional. A pass over u (or v) reads
the data once and returns A and B at the new state, which the τ₀-update uses. The
coordinate updates (`GS()`, `AG(h, γ)`, `gauss_update`, `gamma_update`) are those of
`src/coordinate_updates.jl`.
"""
module MatrixSimModel

using LinearAlgebra, Random, SparseArrays, Statistics
using AcceleratedGibbs: GS, AG, gauss_update, gamma_update

const Sampler = Union{GS,AG}

# ===========================================================================
# Data: the two regimes of the paper
# ===========================================================================

"""
Ratings grouped by user (`uptr`, `ucol`, `uy`) and by film (`vptr`, `vrow`, `vy`).
The indices are stored as `Int32` (same sweeps bit for bit, less memory traffic
for the datasets with 10⁷ ratings and more).
"""
struct PMFData
    I1::Int
    I2::Int
    N::Int
    uptr::Vector{Int}
    ucol::Vector{Int32}
    uy::Vector{Float64}
    vptr::Vector{Int}
    vrow::Vector{Int32}
    vy::Vector{Float64}
    sumy2::Float64
end

function PMFData(i::Vector{Int}, j::Vector{Int}, y::Vector{Float64}, I1::Int, I2::Int)
    Y = sparse(i, j, y, I1, I2)                  # one rating per cell at most
    Yt = sparse(Y')
    return PMFData(I1, I2, length(y), Yt.colptr, Int32.(rowvals(Yt)), nonzeros(Yt), Y.colptr,
                   Int32.(rowvals(Y)), nonzeros(Y), sum(abs2, y))
end

"""
    simulate(regime, I; τ0 = 1, seed, regime2_scale = 10) -> (data, truth)

I₁ = I₂ = I, u_i, v_j ~ N(0, 1), and every user-film pair observed once with
probability ϖ: Regime 1 ϖ = 0.1 (the ratings per user grow like I), Regime 2
ϖ = c/√I with c = `regime2_scale` = 10 (like √I). The two regimes coincide at I = 10⁴.
"""
function simulate(regime::Int, I::Int; τ0 = 1.0, seed::Integer = 1, regime2_scale::Real = 10.0)
    regime in (1, 2) || throw(ArgumentError("regime must be 1 or 2"))
    π = regime == 1 ? 0.1 : min(1.0, regime2_scale / sqrt(I))
    rng = Xoshiro(seed)
    u, v = randn(rng, I), randn(rng, I)
    ii, jj, yy = Int[], Int[], Float64[]
    for j in 1:I, i in 1:I
        rand(rng) < π || continue
        push!(ii, i); push!(jj, j); push!(yy, u[i] * v[j] + randn(rng) / sqrt(τ0))
    end
    return PMFData(ii, jj, yy, I, I), (u = u, v = v, τ0 = τ0)
end

# ===========================================================================
# State and sweep
# ===========================================================================

mutable struct PMFState
    u::Vector{Float64}
    v::Vector{Float64}
    τ0::Float64
    A::Float64                  # Σ (u_i v_j)²
    B::Float64                  # Σ u_i v_j y
    vu::Vector{Float64}         # velocities (AG)
    vv::Vector{Float64}
    vτ::Float64
end

function PMFState(D::PMFData, u, v, τ0, rng::AbstractRNG)
    st = PMFState(copy(u), copy(v), τ0, NaN, NaN, randn(rng, D.I1), randn(rng, D.I2),
                  randn(rng))
    return refresh!(st, D)
end

"""Recompute A and B (a u-pass without updates)."""
function refresh!(st::PMFState, D::PMFData)
    A = B = 0.0
    @inbounds for i in 1:D.I1
        S = T = 0.0
        for k in D.uptr[i]:(D.uptr[i + 1] - 1)
            vj = st.v[D.ucol[k]]
            S += vj^2
            T += vj * D.uy[k]
        end
        A += st.u[i]^2 * S
        B += st.u[i] * T
    end
    st.A, st.B = A, B
    return st
end

"""
Pass over one side (`x` updated, `o` the other side), conditionally independent
coordinates; returns (A, B) at the new state.
"""
function side_pass!(x, vel, o, ptr, idx, ys, st::PMFState, S::Sampler, coef, rng)
    τ0 = st.τ0
    A = B = 0.0
    @inbounds for i in eachindex(x)
        s = t = 0.0
        for k in ptr[i]:(ptr[i + 1] - 1)
            oj = o[idx[k]]
            s += oj^2
            t += oj * ys[k]
        end
        q = 1 + τ0 * s
        x[i], vel[i] = gauss_update(x[i], τ0 * t / q, q, vel[i], S, coef, rng)
        A += x[i]^2 * s
        B += x[i] * t
    end
    st.A, st.B = A, B
    return st
end

u_pass!(st, D, S, coef, rng) = side_pass!(st.u, st.vu, st.v, D.uptr, D.ucol, D.uy, st, S, coef, rng)
v_pass!(st, D, S, coef, rng) = side_pass!(st.v, st.vv, st.u, D.vptr, D.vrow, D.vy, st, S, coef, rng)

"""τ₀ | rest ~ Gamma(c + N/2, scale (1/d₀ + RSS/2)⁻¹), with a full step h for AG."""
function τ_update!(st::PMFState, D::PMFData, S::Sampler, rng; c = 1.0, d0 = 1.0)
    rss = D.sumy2 - 2 * st.B + st.A
    α, θ = c + D.N / 2, 1 / (1 / d0 + rss / 2)
    st.τ0, st.vτ = gamma_update(st.τ0, α, θ, st.vτ, S, rng)
    return st
end

"""One forward–backward sweep: τ₀ (h), u (h/2), v (h), u (h/2)."""
function sweep!(st::PMFState, D::PMFData, S::Sampler, rng)
    half = S isa AG ? S.half : nothing
    full = S isa AG ? S.full : nothing
    τ_update!(st, D, S, rng)
    u_pass!(st, D, S, half, rng)
    v_pass!(st, D, S, full, rng)
    u_pass!(st, D, S, half, rng)
    return st
end

"""Monitored quantities, invariant under (u, v) → (-u, -v): τ₀, ‖u‖²/I₁, ‖v‖²/I₂."""
const MONITOR_NAMES = ["tau0", "u_sq", "v_sq"]
monitor(st::PMFState) = [st.τ0, mean(abs2, st.u), mean(abs2, st.v)]

end # module
