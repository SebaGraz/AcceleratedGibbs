# ===========================================================================
# Gaussian test targets of the paper (Section "Numerical illustration on quadratic
# potentials"): N(0, Q⁻¹) with Q = R diag(λ) R', the eigenvalues λ in [1/η, 1] following
# one of three cases and R a Haar rotation, and the tuning rule of AG on them.
# ===========================================================================

const COVARIANCE_CASES = (:one_long, :all_long_but_one, :linear)
# Step size of AG in the Gaussian numerics: h = 5/√ℓ, ℓ = λ_max(Q̄), for each target.
const AG_STEP_CONSTANT = 5.0
ag_step_size(ℓ::Real) = AG_STEP_CONSTANT / sqrt(ℓ)

function covariance_case_label(case::Symbol)
    case === :one_long && return "one long direction"
    case === :all_long_but_one && return "d - 1 long directions"
    case === :linear && return "linear interpolation"
    throw(ArgumentError("unknown covariance case $case"))
end
case_title(case_index, case) = "Case $case_index: " * replace(covariance_case_label(case), " - " => " − ")

"""
    precision_eigenvalues(case, d, η)

Eigenvalues of the precision matrices of the three cases, all in `[1/η, 1]` and with the
smallest one (the longest direction) last:

- `:one_long`: `diag(1, …, 1, 1/η)`;
- `:all_long_but_one`: `diag(1, 1/η, …, 1/η)`;
- `:linear`: `1 - k(η - 1)/(η(d - 1))`, `k = 0, …, d - 1`, linear from `1` to `1/η`.
"""
function precision_eigenvalues(case::Symbol, d::Int, η::Float64)
    case === :one_long && return [ones(d - 1); 1 / η]
    case === :all_long_but_one && return [1.0; fill(1 / η, d - 1)]
    case === :linear && return [1 - k * (η - 1) / (η * (d - 1)) for k in 0:(d - 1)]
    throw(ArgumentError("unknown covariance case $case"))
end

"""
    random_rotation(rng, d)

Haar-uniform rotation of `SO(d)`: a Gaussian QR factorization with the sign correction,
then one reflection if the determinant is negative.
"""
function random_rotation(rng::AbstractRNG, d::Int)
    factorization = qr(randn(rng, d, d))
    rotation = Matrix(factorization.Q) * Diagonal(sign.(diag(factorization.R)))
    det(rotation) < 0.0 && (rotation[:, 1] .*= -1.0)
    return rotation
end

"""
    rotated_target(case, d, η, rotation_seed) -> (Q, Σ½)

Precision `Q = R Λ R'` of a test case and the square root `Σ½ = R Λ^{-1/2} R'` of its
covariance, for a Haar rotation `R` drawn from `rotation_seed`.
"""
function rotated_target(case::Symbol, d::Int, η::Float64, rotation_seed::Int)
    R = random_rotation(Xoshiro(rotation_seed), d)
    λ = precision_eigenvalues(case, d, η)
    Q = Matrix(Symmetric(R * Diagonal(λ) * R'))
    Σ½ = Matrix(Symmetric(R * Diagonal(1 ./ sqrt.(λ)) * R'))
    return Q, Σ½
end

"""Seed of the rotation of a (case, η, repetition): shared by all the scripts, so that they draw the same targets."""
rotation_seed(seed, case_index, η_index, repetition) =
    seed + 1_000_000 * case_index + 10_000 * η_index + 100 * repetition + 1

"""Extreme eigenvalues `(m, ℓ)` of `Q̄ = D^{-1/2} Q D^{-1/2}`; the κ of the paper is `ℓ/m`."""
normalized_spectrum(Q::AbstractMatrix) = extrema(eigvals(Symmetric(jacobi_normalize(Q))))

"""`Σ^{1/2}` of the state `(x, v)` of AG, `diag(Q^{-1/2}, I_d)`."""
velocity_sqrt_covariance(Σ½) = cat(Σ½, Matrix{Float64}(I, size(Σ½)...); dims = (1, 2))
