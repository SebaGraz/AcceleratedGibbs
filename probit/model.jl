"""
GS, AG and NUTS on the probit model with random intercepts and their pairwise
interactions for the voter turnout data (CPS 2004, `data/dat_cps_2004.csv`), with the
data augmentation of Albert & Chib (1993):

    zᵢ | θ ~ N(vᵢᵀθ, 1),   yᵢ = 1{zᵢ > 0},   vᵢᵀθ = xᵢᵀβ + Σ_k a⁽ᵏ⁾_{g_k(i)},
    β ~ N(0, 10² I),   a⁽ᵏ⁾_j | τ_k ~ N(0, 1/τ_k),   τ_k ~ Gamma(a, rate b),

with `vote ~ z_inc + z_incstt + z_trnprv + (1|age) + (1|eth) + (1|stt) + (1|inc) +
(1|age&eth) + (1|age&stt) + (1|age&inc) + (1|eth&stt) + (1|eth&inc) + (1|stt&inc)`:
4 fixed effects β, the K = 10 sets of random intercepts of the four factors and of their
six pairwise interactions (one level per observed cell: the model with two-way
interactions of Section 6.2 of Pandolfi, Papaspiliopoulos and Zanella, arXiv:2411.04729),
and one precision τ_k per set, with a = b = 0.01 in the paper (`TAU_PRIOR`).
θ = (a⁽¹⁾, …, a⁽ᴷ⁾, β) has p = 786 coordinates (64 main effects, 718 cells — one
eth × stt cell is empty — and 4 fixed effects).

Given τ the target π(θ, z | y, τ) is a Gaussian truncated to the orthant
{(2yᵢ - 1) zᵢ > 0}, and every full conditional is available:

- θⱼ | θ₋ⱼ, z, τ ~ N(mⱼ, 1/qⱼ), qⱼ = Σᵢ Vᵢⱼ² + λⱼ, with λⱼ = τ_k for the levels of set
  k and 10⁻² for β: affine Gaussianizing map √qⱼ (θⱼ - mⱼ);
- zᵢ | θ ~ N(ηᵢ, 1) truncated to the sign of yᵢ: its Gaussianizing map is computed by
  `tn_gaussianize` and the inverse by `tn_degaussianize`, in log space;
- τ_k | θ ~ Gamma(a + I_k/2, rate b + ‖a⁽ᵏ⁾‖²/2), with I_k the levels of set k: the map
  Φ⁻¹ ∘ F_Gamma and its inverse are evaluated in log space (`gamma_update`)

(`src/coordinate_updates.jl`, with the samplers `GS()` and `AG(h, γ)`).

Scan. GS and AG use the forward–backward scan over the coordinates
(z₁, …, z_n, τ₁, …, τ_K, θ₁, …, θ_p). Given θ the zᵢ and the τ_k are conditionally
independent, so the backward pass over them that ends a sweep and the forward pass that
starts the next compose into a single update of each for a full step h (AG) or a single
exact draw (GS). One sweep is therefore implemented as

    z-pass (step h),  τ-pass (h),  θ₁, …, θ_{p-1} (h/2),  θ_p (h),  θ_{p-1}, …, θ₁ (h/2),

which is the forward–backward sweep up to the first and last half step. The residual
r = z - Vθ is cached, so a θⱼ-update reads column j of V twice and a zᵢ-update costs
O(1) plus the special functions of the maps.

NUTS samples the posterior of x = (θ, log σ₁, …, log σ_K), σ_k = τ_k^{-1/2}, with z
integrated out.
"""
module ProbitModel

using CSV, DataFrames
using LinearAlgebra, Random, SparseArrays, Statistics
using MixedModels, StatsModels
using StatsFuns: normlogcdf, normlogpdf
using AcceleratedGibbs: GS, AG, uld_step, gamma_update, tn_logtails, tn_gaussianize,
                        tn_degaussianize

const Sampler = Union{GS,AG}
const DATA = normpath(joinpath(@__DIR__, "..", "data", "dat_cps_2004.csv"))
const FORMULA = @formula(vote ~ z_inc + z_incstt + z_trnprv +
                                (1 | age) + (1 | eth) + (1 | stt) + (1 | inc) +
                                (1 | age & eth) + (1 | age & stt) + (1 | age & inc) +
                                (1 | eth & stt) + (1 | eth & inc) + (1 | stt & inc))
const PRIOR_SD_BETA = 10.0             # β ~ N(0, 10² I)
const TAU_PRIOR = (0.01, 0.01)         # τ_k ~ Gamma(0.01, rate 0.01): the prior of the paper
const FAR_INTERCEPT = 3.0              # intercept of the start out of stationarity

# ===========================================================================
# Data and design
# ===========================================================================

zscore(x) = (x .- mean(x)) ./ std(x)

"""
    load_voter(; N = nothing, rng = Xoshiro(1))

The voter data and, if `N` is given, a uniform subsample of `N` rows without
replacement (quick tests). The column `z_incstt` holds raw state income (mean ≈ 45 000)
despite its name; it is standardised like the other `z_` covariates, otherwise its fixed
effect is almost collinear with the intercept.
"""
function load_voter(; N::Union{Nothing,Int} = nothing, rng::AbstractRNG = Xoshiro(1))
    df = CSV.read(DATA, DataFrame; select = [:vote, :stt, :eth, :inc, :age, :reg,
                                             :z_inc, :z_incstt, :z_trnprv])
    dropmissing!(df)
    df.z_incstt = zscore(Float64.(df.z_incstt))
    if !isnothing(N) && N < nrow(df)
        df = df[sort!(randperm(rng, nrow(df))[1:N]), :]
    end
    return df
end

"""A set of random intercepts: `G` levels, in the columns `first`, …, `first + G - 1` of the design."""
struct REBlock
    name::String
    G::Int
    first::Int
end
columns(B::REBlock) = B.first:(B.first + B.G - 1)

_label(term::StatsModels.InteractionTerm) = join(_label.(term.terms), "&")
_label(term) = string(term.sym)
coltable(df) = NamedTuple{Tuple(Symbol.(names(df)))}(Tuple(eachcol(df)))

"""
Probit problem: design `V = [Z₁ ⋯ Z_K X]` (n × p: the indicator columns of the sets of
random intercepts, then the fixed effects), signs `s = 2y - 1`, column sums of squares
`colsq`, names of the coordinates of θ, and the prior (a, b) of the precisions.
"""
struct ProbitProblem
    N::Int
    p::Int
    V::SparseMatrixCSC{Float64,Int}
    s::Vector{Float64}
    colsq::Vector{Float64}             # Σᵢ Vᵢⱼ²
    names::Vector{String}
    fixed::UnitRange{Int}
    blocks::Vector{REBlock}
    τ_prior::NTuple{2,Float64}
end

"""
    build_probit(; N = nothing, τ_prior = TAU_PRIOR)

The probit problem on the voter data (a subsample of `N` rows if given), with the design
built by MixedModels from `FORMULA`.
"""
function build_probit(; N::Union{Nothing,Int} = nothing, τ_prior = TAU_PRIOR)
    a, b = Float64.(τ_prior)
    a > 0 && b > 0 || throw(ArgumentError("τ_prior = (a, b) must have a, b > 0"))
    table = coltable(load_voter(; N))
    schema_formula = MixedModels.schematize(FORMULA, table, Dict{Symbol,Any}())
    y, terms = MixedModels.modelcols(schema_formula, table)
    remats = terms[2:end]
    random = sparse.(remats)
    V = convert(SparseMatrixCSC{Float64,Int}, sparse(hcat(random..., sparse(terms[1]))))
    n, p = size(V)
    blocks, names = REBlock[], Vector{String}(undef, p)
    offset = 0
    for (remat, Z) in zip(remats, random)
        B = REBlock(_label(remat.trm), size(Z, 2), offset + 1)
        push!(blocks, B)
        names[columns(B)] .= ["$(B.name)[$g]" for g in 1:B.G]
        offset += B.G
    end
    fixed = (offset + 1):p
    fixed_names = string.(StatsModels.coefnames(schema_formula.rhs[1]))
    names[fixed] .= fixed_names isa AbstractVector ? fixed_names : [fixed_names]
    return ProbitProblem(n, p, V, 2 .* Float64.(y) .- 1, vec(sum(abs2, V; dims = 1)), names,
                         fixed, blocks, (a, b))
end

# ===========================================================================
# State and sweep
# ===========================================================================

"""
State of a chain: θ, z, the residual r = z - Vθ, the precisions τ_k of the sets of random
intercepts with the prior precision λⱼ and qⱼ = Σᵢ Vᵢⱼ² + λⱼ of every θⱼ that follow from
them, and (AG) the velocities of the z-, θ- and τ-coordinates.
"""
mutable struct ProbitState
    θ::Vector{Float64}
    z::Vector{Float64}
    r::Vector{Float64}
    vz::Vector{Float64}
    vθ::Vector{Float64}
    τ::Vector{Float64}
    vτ::Vector{Float64}
    λ::Vector{Float64}
    q::Vector{Float64}
end

"""
    initial_state(P, rng; far = false)

Start shared by all samplers for a given `rng`: β = 0 and τ_k = 1 (their prior means),
a⁽ᵏ⁾_j ~ N(0, 1) (a draw from the prior of the levels given τ_k = 1), zᵢ drawn from its
full conditional given θ and velocities from N(0, I). With `far`, the start out of
stationarity of the trace figure: the same state with the intercept at `FAR_INTERCEPT`
= 3, about 8 posterior standard deviations above its posterior mean.
"""
function initial_state(P::ProbitProblem, rng::AbstractRNG; far::Bool = false)
    θ = zeros(P.p)
    λ = fill(PRIOR_SD_BETA^-2, P.p)
    for B in P.blocks, j in columns(B)
        θ[j] = randn(rng)
        λ[j] = 1.0
    end
    q = P.colsq .+ λ
    far && (θ[findfirst(==("(Intercept)"), P.names)] = FAR_INTERCEPT)
    η = P.V * θ
    z = similar(η)
    @inbounds for i in 1:P.N
        α = -P.s[i] * η[i]
        z[i] = η[i] + P.s[i] * tn_degaussianize(randn(rng), α, tn_logtails(α)...)
    end
    return ProbitState(θ, z, z .- η, randn(rng, P.N), randn(rng, P.p), ones(length(P.blocks)),
                       randn(rng, length(P.blocks)), λ, q)
end

"""zᵢ | θ for all i (conditionally independent): exact draw or AG step h."""
function z_pass!(st::ProbitState, P::ProbitProblem, S::Sampler, rng::AbstractRNG)
    @inbounds for i in 1:P.N
        sᵢ = P.s[i]
        η = st.z[i] - st.r[i]
        α = -sᵢ * η
        lSa, lFa = tn_logtails(α)
        y = if S isa GS
            randn(rng)
        else
            y0 = tn_gaussianize(sᵢ * (st.z[i] - η), α, lSa, lFa)
            y1, st.vz[i] = uld_step(y0, st.vz[i], S.full, rng)
            y1
        end
        zᵢ = η + sᵢ * tn_degaussianize(y, α, lSa, lFa)
        st.r[i] += zᵢ - st.z[i]
        st.z[i] = zᵢ
    end
    return st
end

"""
τ_k | θ ~ Gamma(a + I_k/2, rate b + ‖a⁽ᵏ⁾‖²/2) for every set (conditionally independent):
exact draw or AG step h; then λⱼ = τ_k and qⱼ for the levels of the set.
"""
function τ_pass!(st::ProbitState, P::ProbitProblem, S::Sampler, rng::AbstractRNG)
    a, b = P.τ_prior
    @inbounds for (k, B) in enumerate(P.blocks)
        cols = columns(B)
        ss = 0.0
        for j in cols
            ss += st.θ[j]^2
        end
        st.τ[k], st.vτ[k] = gamma_update(st.τ[k], (length(cols) + 2a) / 2, 1 / (b + ss / 2),
                                         st.vτ[k], S, rng)
        for j in cols
            st.λ[j] = st.τ[k]
            st.q[j] = P.colsq[j] + st.τ[k]
        end
    end
    return st
end

"""θⱼ | θ₋ⱼ, z, τ with the affine map y = √qⱼ (θⱼ - mⱼ); r -= Δ V[:, j]."""
@inline function θ_update!(st::ProbitState, P::ProbitProblem, S::Sampler, j::Int,
                           full::Bool, rng::AbstractRNG)
    V = P.V
    rows, vals = rowvals(V), nonzeros(V)
    range = nzrange(V, j)
    q = st.q[j]
    g = -st.λ[j] * st.θ[j]
    @inbounds @simd for k in range
        g += vals[k] * st.r[rows[k]]
    end
    sq = sqrt(q)
    m = st.θ[j] + g / q
    y = if S isa GS
        randn(rng)
    else
        y1, st.vθ[j] = uld_step(sq * (st.θ[j] - m), st.vθ[j], full ? S.full : S.half, rng)
        y1
    end
    Δ = m + y / sq - st.θ[j]
    st.θ[j] += Δ
    @inbounds @simd for k in range
        st.r[rows[k]] -= Δ * vals[k]
    end
    return st
end

"""One forward–backward sweep (see the module docstring)."""
function sweep!(st::ProbitState, P::ProbitProblem, S::Sampler, rng::AbstractRNG)
    z_pass!(st, P, S, rng)
    τ_pass!(st, P, S, rng)
    p = P.p
    for j in 1:(p - 1)
        θ_update!(st, P, S, j, false, rng)
    end
    θ_update!(st, P, S, p, true, rng)
    for j in (p - 1):-1:1
        θ_update!(st, P, S, j, false, rng)
    end
    return st
end

"""Monitored quantities: θ and the standard deviations σ_k = τ_k^{-1/2} of the sets."""
monitor_names(P::ProbitProblem) = vcat(P.names, ["sigma[$(B.name)]" for B in P.blocks])
monitor(st::ProbitState, P::ProbitProblem) = vcat(st.θ, 1 ./ sqrt.(st.τ))

"""Recompute r = z - Vθ (guards against drift of the cached residual)."""
refresh!(st::ProbitState, P::ProbitProblem) = (st.r .= st.z .- P.V * st.θ; st)

# ===========================================================================
# Posterior of x = (θ, log σ₁, …, log σ_K) with z integrated out (NUTS baseline)
# ===========================================================================

nuts_dim(P::ProbitProblem) = P.p + length(P.blocks)
nuts_position(st::ProbitState, P::ProbitProblem) = vcat(st.θ, -0.5 .* log.(st.τ))

"""
    logpost_grad(P, x, η, w) -> (log π(x | y), ∇log π(x | y))

x = (θ, ψ) with ψ_k = log σ_k (Jacobian included: τ_k ~ Gamma(a, rate b) gives
p(ψ_k) ∝ exp(-2aψ_k - b e^{-2ψ_k})), centred parametrisation of the levels:

    log π = Σᵢ log Φ(sᵢvᵢᵀθ) - ‖β‖²/200 + Σ_k [-(2a + I_k)ψ_k - e^{-2ψ_k}(b + ‖a⁽ᵏ⁾‖²/2)] + const.

`η` and `w` are n-vector work buffers; the gradient is a new vector.
"""
function logpost_grad(P::ProbitProblem, x::AbstractVector, η::Vector{Float64},
                      w::Vector{Float64})
    p = P.p
    θ = view(x, 1:p)
    mul!(η, P.V, θ)
    lp = 0.0
    @inbounds for i in 1:P.N
        t = P.s[i] * η[i]
        lΦ = normlogcdf(t)
        lp += lΦ
        w[i] = P.s[i] * exp(normlogpdf(t) - lΦ)
    end
    g = P.V' * w
    resize!(g, length(x))
    λβ = PRIOR_SD_BETA^-2
    @inbounds for j in P.fixed
        g[j] -= λβ * θ[j]
        lp -= 0.5 * λβ * θ[j]^2
    end
    a, b = P.τ_prior
    c0 = -2a
    @inbounds for (k, B) in enumerate(P.blocks)
        cols = columns(B)
        ψ = x[p + k]
        τ = exp(-2ψ)
        ss = 0.0
        for j in cols
            ss += θ[j]^2
            g[j] -= τ * θ[j]
        end
        lp += (c0 - length(cols)) * ψ - τ * (b + ss / 2)
        g[p + k] = (c0 - length(cols)) + τ * (2b + ss)
    end
    return lp, g
end

"""`f(x) -> (log π, ∇)` with its own work buffers, for `NUTSBaseline.Target`."""
function logpost_grad_closure(P::ProbitProblem)
    η, w = zeros(P.N), zeros(P.N)
    return x -> logpost_grad(P, x, η, w)
end

"""
Initial NUTS metric at the state `st`: the conditional variances 1/qⱼ used by GS for θ,
and 1/(2τ_k(2b + ‖a⁽ᵏ⁾‖²)), the inverse curvature of the log posterior in ψ_k, for the log
standard deviations.
"""
function nuts_jacobi_minv(st::ProbitState, P::ProbitProblem)
    b = P.τ_prior[2]
    return vcat(1 ./ st.q, [1 / (2 * st.τ[k] * (2b + sum(abs2, view(st.θ, columns(B)))))
                            for (k, B) in enumerate(P.blocks)])
end

"""Monitored quantities of `monitor` from the NUTS position x."""
nuts_monitor(P::ProbitProblem, x::AbstractVector) =
    vcat(view(x, 1:P.p), exp.(view(x, (P.p + 1):length(x))))

end # module
