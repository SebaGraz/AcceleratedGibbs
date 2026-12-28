# ===========================================================================
# Autoregressive matrices of one sweep on a Gaussian target N(μ, Q⁻¹).
#
# On a Gaussian target the samplers are Gaussian autoregressions Z⁺ = A Z + noise, with
# Z = x - μ for the two Gibbs samplers and Z = (x - μ, v) for the versions of AG. The
# spectral radius ρ(A) gives the relaxation time T_rel = 1/(1 - ρ) in sweeps, in closed
# form (no chain is simulated). RS-AG is a mixture of d autoregressions; its mean matrix
# gives a lower bound on its relaxation time.
# ===========================================================================

function check_symmetric(Q::AbstractMatrix)
    norm(Q - Q', Inf) <= 1e-10 * norm(Q, Inf) || throw(ArgumentError("Q must be symmetric"))
    return nothing
end

"""
    ar_matrix(sampler, Q)

Autoregressive matrix of one sweep of `sampler` on N(μ, Q⁻¹):

- `GS()`: the `d × d` matrix on `x - μ`, similar to the symmetric Gauss–Seidel iteration
  matrix `I - ((I + L)(I + L'))⁻¹ Q̄` of `Q̄ = I + L + L'` (`jacobi_normalize`);
- `DSGS()`: the `d × d` matrix on `x - μ`, similar to the Gauss–Seidel iteration matrix
  `I - (I + L)⁻¹ Q̄`;
- `AG(h, γ)`: the `2d × 2d` matrix on `(x - μ, v)`,
  `M_1(h/2) ⋯ M_{d-1}(h/2) M_d(h) M_{d-1}(h/2) ⋯ M_1(h/2)`, with `M_i(t)` the matrix of
  the update of coordinate `i` for a time `t` (`coordinate_ar_matrices`);
- `DSAG(h, γ)`: `M_d(h) ⋯ M_1(h)`;
- `RSAG(h, γ)`: the mean matrix `(1/d) Σ_i M_i(h)` of ONE of the `d` updates of a sweep,
  that is `E[Z⁺ | Z] = A Z` (RS-AG is not a Gaussian autoregression).
"""
function ar_matrix(::GS, Q::AbstractMatrix)
    Q̄ = jacobi_normalize(Q)
    check_symmetric(Q̄)
    d = size(Q̄, 1)
    P = LowerTriangular(Matrix{Float64}(I, d, d) + tril(Q̄, -1))
    return to_original(Matrix{Float64}(I, d, d) - P' \ (P \ Q̄), Q)
end

function ar_matrix(::DSGS, Q::AbstractMatrix)
    Q̄ = jacobi_normalize(Q)
    check_symmetric(Q̄)
    d = size(Q̄, 1)
    return to_original(Matrix{Float64}(I, d, d) - LowerTriangular(tril(Q̄)) \ Q̄, Q)
end

"""Matrix on `x - μ` of the autoregression with matrix `C` on `D^{1/2}(x - μ)`."""
function to_original(C::AbstractMatrix, Q::AbstractMatrix)
    D½ = Diagonal(sqrt.(diag(Q)))
    return D½ \ C * D½
end

function ar_matrix(S::AG, Q::AbstractMatrix)
    d = LinearAlgebra.checksquare(Q)
    W, apply! = slice_products(Q)
    forward_backward(i -> apply!(i, i == d ? S.full : S.half), d)
    return permutedims(W)
end

function ar_matrix(S::DSAG, Q::AbstractMatrix)
    d = LinearAlgebra.checksquare(Q)
    W, apply! = slice_products(Q)
    for i in 1:d
        apply!(i, S.full)
    end
    return permutedims(W)
end

ar_matrix(S::RSAG, Q::AbstractMatrix) = sum(coordinate_ar_matrices(Q, S.h, S.γ)) / size(Q, 1)

"""
`W = I` and the function `apply!(i, coef)` that replaces `W'` by `M_i W'`, with `M_i` the
matrix of the update of coordinate `i` with the coefficients `coef`. `M_i` changes rows
`i` and `d + i` only, so the product of a sweep costs `O(d³)`.
"""
function slice_products(Q::AbstractMatrix)
    d = LinearAlgebra.checksquare(Q)
    isq = inverse_sqrt_diagonal(Q)
    W = Matrix{Float64}(I, 2d, 2d)
    r = zeros(2d)
    function apply!(i, coef)
        a, b, c, e = coef
        s = isq[i]
        mul!(r, view(W, :, 1:d), view(Q, i, :))
        @views W[:, i] .+= ((a - 1) * s^2) .* r .+ (b * s) .* W[:, d + i]
        @views W[:, d + i] .= (c * s) .* r .+ e .* W[:, d + i]
        return nothing
    end
    return W, apply!
end

"""
    coordinate_ar_matrices(Q, h, γ) -> [M_1(h), …, M_d(h)]

The `2d × 2d` matrices on `(x - μ, v)` of the update of AG of each coordinate for a time
`h` with friction `γ`. `M_i` differs from the identity in rows `i` and `d + i` only.
"""
function coordinate_ar_matrices(Q::AbstractMatrix, h::Real, γ::Real)
    d = LinearAlgebra.checksquare(Q)
    a, b, c, e = uld_slice_coefficients(1.0, Float64(γ), Float64(h))
    isq = inverse_sqrt_diagonal(Q)
    return map(1:d) do i
        s = isq[i]
        M = Matrix{Float64}(I, 2d, 2d)
        @views M[i, 1:d] .+= ((a - 1) * s^2) .* Q[i, :]
        M[i, d + i] = b * s
        @views M[d + i, 1:d] .= (c * s) .* Q[i, :]
        M[d + i, d + i] = e
        M
    end
end

"""
    spectral_radius(A)
    spectral_radius(sampler, Q)

Largest modulus of the eigenvalues of the matrix `A`, or of the autoregressive matrix of
one sweep of `sampler` on N(μ, Q⁻¹). For `RSAG` it is `ρ(Ā)^d`, with `Ā` the mean matrix
of one of the `d` updates of a sweep.
"""
spectral_radius(A::AbstractMatrix) = maximum(abs, eigvals(A))
spectral_radius(S::Sampler, Q::AbstractMatrix) = spectral_radius(ar_matrix(S, Q))
spectral_radius(S::RSAG, Q::AbstractMatrix) = spectral_radius(ar_matrix(S, Q))^size(Q, 1)

"""
    relaxation_time(ρ)
    relaxation_time(sampler, Q)

Relaxation time `T_rel = 1/(1 - ρ)` in sweeps, from the spectral radius `ρ` of one sweep.
For `RSAG` it is the lower bound `1/(1 - ρ(Ā)^d)` given by its mean matrix.
"""
relaxation_time(ρ::Real) = 1 / (1 - ρ)
relaxation_time(S::Sampler, Q::AbstractMatrix) = relaxation_time(spectral_radius(S, Q))
