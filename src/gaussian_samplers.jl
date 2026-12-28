# ===========================================================================
# The five algorithms on a Gaussian target N(μ, Q⁻¹).
#
# Given x_{-i}, the coordinate x_i is N(x_i - g_i/q_i, 1/q_i), with g = Q(x - μ) and
# q_i = Q[i, i], so its standardised value is u = g_i/√q_i. All the samplers keep g up to
# date (one column addition g += Δ Q[:, i] per coordinate update) and differ only in the
# update of u and in the order in which the coordinates are visited:
#
#   GS      u ← N(0, 1)                               1, …, d-1, d, d-1, …, 1
#   DSGS    u ← N(0, 1)                               1, …, d
#   AG      (u, v_i) ← exact slice step of h/2 or h   1, …, d-1 (h/2), d (h), d-1, …, 1 (h/2)
#   DSAG    (u, v_i) ← exact slice step of h          1, …, d
#   RSAG    (u, v_i) ← exact slice step of h          d coordinates, uniformly at random
#
# One sweep of GS and AG costs 2d - 1 column additions (about two matrix-vector
# products with Q), one sweep of the other three d column additions.
# ===========================================================================

"""
    GaussianChain(sampler, Q, x; μ = zeros(d), v = randn(rng, d), rng = Random.default_rng())

State of `sampler` (`GS()`, `DSGS()`, `AG(h, γ)`, `DSAG(h, γ)` or `RSAG(h, γ)`) on the
target N(μ, Q⁻¹), started at the position `x` (copied) and, for the three versions of AG,
at the velocity `v`. `Q` is a dense or a sparse symmetric positive definite matrix.

`sweep!(chain, rng)` does one sweep and `sample!(chain, N; rng)` returns the positions
after each of `N` sweeps. The fields `x` and `v` hold the current state, `g` the cached
gradient `Q(x - μ)`: call `refresh!(chain)` after changing `x` from outside.
"""
struct GaussianChain{S<:Sampler,M<:AbstractMatrix{Float64}}
    sampler::S
    Q::M
    μ::Vector{Float64}
    x::Vector{Float64}
    v::Vector{Float64}
    g::Vector{Float64}          # cached gradient Q(x - μ)
    isq::Vector{Float64}        # q_i^{-1/2}
end

function GaussianChain(sampler::Sampler, Q::AbstractMatrix{Float64}, x::AbstractVector{<:Real};
                       μ::AbstractVector{<:Real} = zeros(length(x)),
                       rng::AbstractRNG = Random.default_rng(),
                       v::AbstractVector{<:Real} = sampler isa Union{GS,DSGS} ? zeros(length(x)) :
                                                   randn(rng, length(x)))
    d = length(x)
    d > 0 || throw(ArgumentError("x must be nonempty"))
    size(Q) == (d, d) || throw(DimensionMismatch("Q must be $d × $d"))
    length(μ) == d || throw(DimensionMismatch("μ must have length $d"))
    length(v) == d || throw(DimensionMismatch("v must have length $d"))
    chain = GaussianChain(sampler, Q, Vector{Float64}(μ), Vector{Float64}(x), Vector{Float64}(v),
                          zeros(d), inverse_sqrt_diagonal(Q))
    return refresh!(chain)
end

"""`q_i^{-1/2}` for the diagonal entries `q_i` of `Q`, which must be positive."""
function inverse_sqrt_diagonal(Q::AbstractMatrix)
    d = LinearAlgebra.checksquare(Q)
    isq = zeros(d)
    for i in 1:d
        q = Q[i, i]
        q > 0.0 || throw(ArgumentError("Q must be positive definite: got Q[$i,$i] = $q"))
        isq[i] = inv(sqrt(q))
    end
    return isq
end

"""
    jacobi_normalize(Q)

`Q̄ = D^{-1/2} Q D^{-1/2}` with `D = diag(Q)`: the precision of `D^{1/2}(X - μ)`, which
has unit diagonal. The condition number κ of the paper is that of `Q̄`.
"""
function jacobi_normalize(Q::AbstractMatrix)
    isq = inverse_sqrt_diagonal(Q)
    return Diagonal(isq) * Matrix{Float64}(Q) * Diagonal(isq)
end

"""Recompute the cached gradient `g = Q(x - μ)` of a chain from its position."""
function refresh!(C::GaussianChain)
    mul!(C.g, C.Q, C.x .- C.μ)
    return C
end

# ---------------------------------------------------------------------------
# Coordinate updates with a cached gradient
# ---------------------------------------------------------------------------

"""`x_i ← x_i + Δ` and `g ← g + Δ Q[:, i]`, which keeps `g = Q(x - μ)`: one column addition."""
@inline function move_coordinate!(x::Vector{Float64}, g::Vector{Float64}, Q::AbstractMatrix,
                                  i::Int, Δ::Float64)
    @inbounds begin
        x[i] += Δ
        @simd for j in eachindex(g)
            g[j] += Δ * Q[j, i]
        end
    end
    return nothing
end

"""Sparse `Q`: the same move over the stored entries of `Q[:, i]`, so a sweep costs `O(nnz(Q))`."""
@inline function move_coordinate!(x::Vector{Float64}, g::Vector{Float64},
                                  Q::SparseMatrixCSC{Float64}, i::Int, Δ::Float64)
    rows = rowvals(Q)
    vals = nonzeros(Q)
    @inbounds begin
        x[i] += Δ
        for k in nzrange(Q, i)
            g[rows[k]] += Δ * vals[k]
        end
    end
    return nothing
end

"""
    gibbs_update!(chain, i, rng)

Gibbs update of coordinate `i`: `x_i` is drawn from its full conditional.
"""
@inline function gibbs_update!(C::GaussianChain, i::Int, rng::AbstractRNG)
    @inbounds begin
        isq = C.isq[i]
        u = C.g[i] * isq
        u⁺ = randn(rng)
    end
    move_coordinate!(C.x, C.g, C.Q, i, (u⁺ - u) * isq)
    return nothing
end

"""
    ag_update!(chain, i, coef, rng)

Coordinate update of AG: the exact step of the slice of coordinate `i` in its
standardised coordinates `(g_i/√q_i, v_i)`, with the coefficients `coef` of the step
(`sampler.half` or `sampler.full`, from `uld_slice_coefficients`).
"""
@inline function ag_update!(C::GaussianChain, i::Int, coef::NTuple{7,Float64}, rng::AbstractRNG)
    @inbounds begin
        isq = C.isq[i]
        u = C.g[i] * isq
        u⁺, C.v[i] = uld_step(u, C.v[i], coef, rng)
    end
    move_coordinate!(C.x, C.g, C.Q, i, (u⁺ - u) * isq)
    return nothing
end

"""Call `update!(i)` in the forward–backward order `1, …, d-1, d, d-1, …, 1`."""
@inline function forward_backward(update!::F, d::Int) where {F}
    for i in 1:(d - 1)
        update!(i)
    end
    update!(d)
    for i in (d - 1):-1:1
        update!(i)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# One sweep of each algorithm
# ---------------------------------------------------------------------------

"""
    sweep!(chain, rng = Random.default_rng())

One sweep of the sampler of the chain.
"""
function sweep!(C::GaussianChain{GS}, rng::AbstractRNG = Random.default_rng())
    forward_backward(i -> gibbs_update!(C, i, rng), length(C.x))
    return C
end

function sweep!(C::GaussianChain{DSGS}, rng::AbstractRNG = Random.default_rng())
    for i in eachindex(C.x)
        gibbs_update!(C, i, rng)
    end
    return C
end

function sweep!(C::GaussianChain{AG}, rng::AbstractRNG = Random.default_rng())
    d, S = length(C.x), C.sampler
    forward_backward(i -> ag_update!(C, i, i == d ? S.full : S.half, rng), d)
    return C
end

function sweep!(C::GaussianChain{DSAG}, rng::AbstractRNG = Random.default_rng())
    for i in eachindex(C.x)
        ag_update!(C, i, C.sampler.full, rng)
    end
    return C
end

function sweep!(C::GaussianChain{RSAG}, rng::AbstractRNG = Random.default_rng())
    d = length(C.x)
    for _ in 1:d
        ag_update!(C, rand(rng, 1:d), C.sampler.full, rng)
    end
    return C
end

"""
    sample!(chain, N; rng = Random.default_rng(), thin = 1, directions = nothing,
            velocities = false) -> X   (or (X, V) with `velocities`)

Run `N` sweeps. Row `n` of `X` is the position after sweep `n * thin` or, if `directions`
(a `d`-vector or a `d × k` matrix) is given, its projections `directions' * x`. With
`velocities = true` the velocities are returned as well, in the same form.
"""
function sample!(C::GaussianChain, N::Integer; rng::AbstractRNG = Random.default_rng(),
                 thin::Integer = 1, directions::Union{Nothing,AbstractVecOrMat} = nothing,
                 velocities::Bool = false)
    N > 0 || throw(ArgumentError("N must be positive"))
    thin > 0 || throw(ArgumentError("thin must be positive"))
    P = directions isa AbstractVector ? reshape(directions, :, 1) : directions
    P === nothing || size(P, 1) == length(C.x) ||
        throw(DimensionMismatch("directions must have $(length(C.x)) rows"))
    X = Matrix{Float64}(undef, N ÷ thin, P === nothing ? length(C.x) : size(P, 2))
    V = velocities ? similar(X) : nothing
    for n in 1:N
        sweep!(C, rng)
        if n % thin == 0
            save_row!(X, n ÷ thin, C.x, P)
            velocities && save_row!(V, n ÷ thin, C.v, P)
        end
    end
    return velocities ? (X, V) : X
end

save_row!(X, j, x, ::Nothing) = (@views X[j, :] .= x; nothing)
function save_row!(X, j, x, P::AbstractMatrix)
    @inbounds for c in axes(P, 2)
        X[j, c] = dot(view(P, :, c), x)
    end
    return nothing
end
