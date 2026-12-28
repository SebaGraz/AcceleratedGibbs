# ===========================================================================
# GS and AG for a Gaussian N(0, Q⁻¹) truncated to the positive orthant
# {x : x_i ≥ 0 for all i}.
#
# Given x_{-i}, x_i ~ N(m_i, 1/q_i) truncated to [0, ∞), with q_i = Q[i, i] and
# m_i = x_i - g_i/q_i, g = Qx. In the standardised coordinate w = √q_i (x_i - m_i) this
# is N(0, 1) truncated to (α_i, ∞), α_i = -√q_i m_i, whose distribution function Π gives
# the Gaussianizing map y = Φ⁻¹(Π(w)) of AG (`tn_gaussianize` in coordinate_updates.jl).
# GS draws y ~ N(0, 1); AG moves (y, v_i) by the exact step of the slice. Both use the
# forward–backward scan.
# ===========================================================================

"""
    TruncatedGaussianChain(sampler, Q, x; v = randn(rng, d), rng = Random.default_rng())

State of `sampler` (`GS()` or `AG(h, γ)`) on N(0, Q⁻¹) truncated to the positive orthant,
started at `x` (which must lie in the orthant) and, for AG, at the velocity `v`.
`sweep!(chain, rng)` does one sweep; `refresh!(chain)` recomputes the cached `g = Qx`.
"""
struct TruncatedGaussianChain{S<:CoordinateSampler,M<:AbstractMatrix{Float64}}
    sampler::S
    Q::M
    x::Vector{Float64}
    v::Vector{Float64}
    g::Vector{Float64}          # cached Q x
    isq::Vector{Float64}        # q_i^{-1/2}
end

function TruncatedGaussianChain(sampler::CoordinateSampler, Q::AbstractMatrix{Float64},
                                x::AbstractVector{<:Real};
                                rng::AbstractRNG = Random.default_rng(),
                                v::AbstractVector{<:Real} = sampler isa GS ? zeros(length(x)) :
                                                            randn(rng, length(x)))
    all(>=(0.0), x) || throw(ArgumentError("x must lie in the orthant"))
    d = length(x)
    size(Q) == (d, d) || throw(DimensionMismatch("Q must be $d × $d"))
    chain = TruncatedGaussianChain(sampler, Q, Vector{Float64}(x), Vector{Float64}(v), zeros(d),
                                   inverse_sqrt_diagonal(Q))
    return refresh!(chain)
end

function refresh!(C::TruncatedGaussianChain)
    mul!(C.g, C.Q, C.x)
    return C
end

"""Update of coordinate `i`: exact draw (GS) or step of AG with the coefficients `coef`."""
@inline function truncated_update!(C::TruncatedGaussianChain, i::Int, coef, rng::AbstractRNG)
    @inbounds begin
        isq = C.isq[i]
        m = C.x[i] - C.g[i] * isq^2
        α = -m / isq
        lSa, lFa = tn_logtails(α)
        y = if C.sampler isa GS
            randn(rng)
        else
            y0 = tn_gaussianize((C.x[i] - m) / isq, α, lSa, lFa)
            y⁺, C.v[i] = uld_step(y0, C.v[i], coef, rng)
            y⁺
        end
        xi = max(m + tn_degaussianize(y, α, lSa, lFa) * isq, 0.0)
    end
    move_coordinate!(C.x, C.g, C.Q, i, xi - C.x[i])
    return nothing
end

function sweep!(C::TruncatedGaussianChain{GS}, rng::AbstractRNG = Random.default_rng())
    forward_backward(i -> truncated_update!(C, i, nothing, rng), length(C.x))
    return C
end

function sweep!(C::TruncatedGaussianChain{AG}, rng::AbstractRNG = Random.default_rng())
    d, S = length(C.x), C.sampler
    forward_backward(i -> truncated_update!(C, i, i == d ? S.full : S.half, rng), d)
    return C
end
