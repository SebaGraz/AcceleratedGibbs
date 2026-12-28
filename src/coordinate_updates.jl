# ===========================================================================
# Coordinate updates shared by every sampler and application.
#
# AG moves one coordinate x_i at a time. With Π the distribution function of its full
# conditional, y = Φ⁻¹(Π(x_i)) is N(0, 1) at stationarity, and (y, v_i) is moved by the
# exact solution of the kinetic Langevin dynamics with invariant law N(0, 1) ⊗ N(0, 1)
# for a time h (or h/2), with friction γ; then x_i = Π⁻¹(Φ(y)). GS replaces y by a fresh
# N(0, 1) draw. This file has
#
#   - the samplers, as types (`GS`, `DSGS`, `AG`, `DSAG`, `RSAG`);
#   - the exact step of the standardised slice (`uld_slice_coefficients`, `uld_step`);
#   - the maps y = Φ⁻¹(Π(x)) and their inverses for the three kinds of full conditionals
#     of the paper: Gaussian (affine map, `gauss_update`), Gamma (`gamma_update`) and
#     truncated Gaussian (`tn_gaussianize`, `tn_degaussianize`).
# ===========================================================================

# ---------------------------------------------------------------------------
# Exact step of the standardised slice
# ---------------------------------------------------------------------------

"""
    uld_slice_coefficients(s, γ, τ) -> (a, b, c, d, l11, l21, l22)

Exact time-`τ` step of the kinetic Langevin dynamics of one coordinate with conditional
precision `s²` and friction `γ`, in the standardised coordinates: `E = exp(τ A)` with
`A = [0 s; -s -γ]` (entries `a, b, c, d`), and the lower Cholesky factor `L` of
`I₂ - E E'` (`L = 0` if `γ = 0`). The samplers of this package use `s = 1`: the coordinate
is standardised first (Jacobi clock: `h_i = h/√q_i`, `γ_i = γ√q_i`).
"""
function uld_slice_coefficients(s::Float64, γ::Float64, τ::Float64)
    E = exp(τ .* [0.0 s; -s -γ])
    a, b, c, e = E[1, 1], E[1, 2], E[2, 1], E[2, 2]
    γ > 0.0 || return (a, b, c, e, 0.0, 0.0, 0.0)

    s11 = 1.0 - (a * a + b * b)
    s21 = -(a * c + b * e)
    s22 = 1.0 - (c * c + e * e)
    l11 = sqrt(max(s11, 0.0))
    l21 = l11 > 0.0 ? s21 / l11 : 0.0
    l22 = sqrt(max(s22 - l21 * l21, 0.0))
    return (a, b, c, e, l11, l21, l22)
end

"""One exact step of the standardised slice: `(y, v) ← E (y, v) + L ξ`, with `c` from `uld_slice_coefficients`."""
@inline function uld_step(y, v, c, rng)
    a, b, cc, e, l11, l21, l22 = c
    ξ1, ξ2 = randn(rng), randn(rng)
    return a * y + b * v + l11 * ξ1, cc * y + e * v + l21 * ξ1 + l22 * ξ2
end

# ---------------------------------------------------------------------------
# The samplers
# ---------------------------------------------------------------------------

"""A sampler of the paper: `GS`, `DSGS`, `AG`, `DSAG` or `RSAG`."""
abstract type Sampler end

"""
    GS()

Gibbs sampler with the forward–backward scan `1, …, d-1, d, d-1, …, 1` (the GS of the
paper): every coordinate is drawn from its full conditional.
"""
struct GS <: Sampler end

"""
    DSGS()

Gibbs sampler with the deterministic scan `1, …, d`.
"""
struct DSGS <: Sampler end

"""
    AG(h, γ)

Accelerated Gibbs with step size `h` and friction `γ`: the forward–backward scan
`1, …, d-1, d, d-1, …, 1`, where the coordinates visited twice move for a time `h/2` and
the one visited once for a time `h`. `half` and `full` hold the coefficients of the two
steps (`uld_slice_coefficients`).
"""
struct AG <: Sampler
    h::Float64
    γ::Float64
    half::NTuple{7,Float64}
    full::NTuple{7,Float64}
end
AG(h::Real, γ::Real) = AG(h, γ, uld_slice_coefficients(1.0, Float64(γ), h / 2),
                          uld_slice_coefficients(1.0, Float64(γ), Float64(h)))

"""
    DSAG(h, γ)

Deterministic-scan AG: the coordinate update of AG in the order `1, …, d`, each with a
full step `h`.
"""
struct DSAG <: Sampler
    h::Float64
    γ::Float64
    full::NTuple{7,Float64}
end
DSAG(h::Real, γ::Real) = DSAG(h, γ, uld_slice_coefficients(1.0, Float64(γ), Float64(h)))

"""
    RSAG(h, γ)

Random-scan AG: one sweep is `d` coordinate updates of AG, each of a coordinate drawn
uniformly at random and with a full step `h`.
"""
struct RSAG <: Sampler
    h::Float64
    γ::Float64
    full::NTuple{7,Float64}
end
RSAG(h::Real, γ::Real) = RSAG(h, γ, uld_slice_coefficients(1.0, Float64(γ), Float64(h)))

# The models of the applications fix the scan (forward–backward) and take one of:
const CoordinateSampler = Union{GS,AG}

# ---------------------------------------------------------------------------
# Gaussian full conditional N(m, 1/q): affine map √q (x - m)
# ---------------------------------------------------------------------------

"""
    gauss_update(x, m, q, v, S, coef, rng) -> (x, v)

Update of a coordinate with full conditional N(m, 1/q): an exact draw (`S = GS()`) or the
step of AG with the coefficients `coef` (`S.half` or `S.full`).
"""
@inline function gauss_update(x, m, q, v, S::CoordinateSampler, coef, rng)
    S isa GS && return m + randn(rng) / sqrt(q), v
    sq = sqrt(q)
    y, v = uld_step(sq * (x - m), v, coef, rng)
    return m + y / sq, v
end

# ---------------------------------------------------------------------------
# Gamma full conditional Gamma(shape α, scale θ): map Φ⁻¹ ∘ F, in log space
# ---------------------------------------------------------------------------

"""Φ⁻¹(F(τ)) for τ ~ Gamma(shape α, scale θ), inverting the smaller tail."""
@inline function gamma_gaussianize(τ::Float64, α::Float64, θ::Float64)
    lF, lS = gammalogcdf(α, θ, τ), gammalogccdf(α, θ, τ)
    return lF < lS ? norminvlogcdf(lF) : norminvlogccdf(lS)
end

"""F⁻¹(Φ(y)), the inverse of `gamma_gaussianize`."""
@inline gamma_degaussianize(y::Float64, α::Float64, θ::Float64) =
    y < 0.0 ? gammainvlogcdf(α, θ, normlogcdf(y)) : gammainvlogccdf(α, θ, normlogccdf(y))

"""
    gamma_update(τ, α, θ, v, S, rng) -> (τ, v)

Update of a coordinate with full conditional Gamma(shape α, scale θ): an exact draw
(`S = GS()`) or a full step h of AG.
"""
@inline function gamma_update(τ, α, θ, v, S::CoordinateSampler, rng)
    S isa GS && return θ * rand(rng, Gamma(α)), v
    y, v = uld_step(gamma_gaussianize(τ, α, θ), v, S.full, rng)
    return gamma_degaussianize(y, α, θ), v
end

# ---------------------------------------------------------------------------
# Truncated-normal full conditional: Gaussianizing map of N(0, 1) truncated to
# (α, ∞), in log space
# ---------------------------------------------------------------------------

# Value of |y| when Π rounds to 0, which happens only for w equal to the truncation
# point in floating point: -Φ⁻¹(eps/2) ≈ 8.2, the most extreme y that the map resolves
# there. It must not be larger: a coordinate that AG has moved below -8.2 is stored as
# w = α and read back with this |y|, so a larger value would give it energy at every
# visit. At stationarity the case has probability ≈ 10⁻¹⁶.
const TN_Y_MAX = 8.2

"""`(log Φ̄(α), log Φ(α))`, the second only when α < 0 (NaN otherwise)."""
@inline tn_logtails(α::Float64) = (normlogccdf(α), α < 0.0 ? normlogcdf(α) : NaN)

"""
    tn_gaussianize(w, α, lSa, lFa) -> Φ⁻¹(Π(w))

Gaussianizing map of N(0, 1) truncated to (α, ∞), with `(lSa, lFa) = tn_logtails(α)`.
The smaller of the two tails Π and 1 - Π is computed in log space and inverted: for
α < 0 and w < 0, Π = (Φ(w) - Φ(α))/Φ̄(α) < 1/2; otherwise 1 - Π = Φ̄(w)/Φ̄(α).
"""
@inline function tn_gaussianize(w::Float64, α::Float64, lSa::Float64, lFa::Float64)
    y = if α < 0.0 && w < 0.0
        lFw = normlogcdf(w)
        norminvlogcdf(lFw + log1mexp(min(lFa - lFw, 0.0)) - lSa)
    else
        l1mΠ = min(normlogccdf(w) - lSa, 0.0)
        l1mΠ < -logtwo ? norminvlogccdf(l1mΠ) : norminvlogcdf(log1mexp(l1mΠ))
    end
    # Π rounds to 0 only at the truncation point (see TN_Y_MAX).
    return isfinite(y) ? y : copysign(TN_Y_MAX, y)
end

"""`Π⁻¹(Φ(y))`, the inverse of `tn_gaussianize`."""
@inline function tn_degaussianize(y::Float64, α::Float64, lSa::Float64, lFa::Float64)
    w = if y > 0.0 || α >= 0.0
        norminvlogccdf(lSa + normlogccdf(y))
    else
        norminvlogcdf(logaddexp(lFa, normlogcdf(y) + lSa))
    end
    return max(w, α)
end
