"""
Accelerated Gibbs (AG) and the Gibbs samplers it is compared with.

The five algorithms of the paper are the subtypes of `Sampler`:

| type          | name in the paper | scan of one sweep                                        |
|:--------------|:------------------|:---------------------------------------------------------|
| `GS()`        | GS                | forward–backward: 1, …, d-1, d, d-1, …, 1 (exact draws)  |
| `DSGS()`      | deterministic-scan GS | 1, …, d (exact draws)                                |
| `AG(h, γ)`    | AG                | forward–backward: 1, …, d-1 (h/2), d (h), d-1, …, 1 (h/2) |
| `DSAG(h, γ)`  | DS-AG             | 1, …, d, each with a full step h                         |
| `RSAG(h, γ)`  | RS-AG             | d coordinates drawn uniformly at random, each with a step h |

Files:

- `coordinate_updates.jl`: the update of one coordinate, shared by every sampler and every
  model (the exact step of the standardised slice, and the Gaussianizing maps of Gaussian,
  Gamma and truncated-Gaussian full conditionals);
- `gaussian_samplers.jl`: the five algorithms on a Gaussian target N(μ, Q⁻¹);
- `autoregressive.jl`: the autoregressive matrices of one sweep of the five algorithms on
  a Gaussian target, their spectral radii and relaxation times;
- `truncated_gaussian.jl`: GS and AG on a Gaussian truncated to the positive orthant.

The models of the applications (crossed random effects, probit, matrix factorization) are
in the folders of the applications; they are built on the coordinate updates of this module.
"""
module AcceleratedGibbs

using LinearAlgebra, Random, SparseArrays
using Distributions: Gamma
using StatsFuns: gammalogcdf, gammalogccdf, gammainvlogcdf, gammainvlogccdf, normlogcdf,
                 normlogccdf, norminvlogcdf, norminvlogccdf, log1mexp, logaddexp, logtwo

include("coordinate_updates.jl")
include("gaussian_samplers.jl")
include("autoregressive.jl")
include("truncated_gaussian.jl")

# the algorithms
export Sampler, GS, DSGS, AG, DSAG, RSAG
# coordinate updates
export uld_slice_coefficients, uld_step, gauss_update, gamma_gaussianize, gamma_degaussianize,
       gamma_update, tn_logtails, tn_gaussianize, tn_degaussianize
# Gaussian targets
export GaussianChain, sweep!, sample!, refresh!, gibbs_update!, ag_update!, jacobi_normalize
# autoregressive matrices
export ar_matrix, coordinate_ar_matrices, spectral_radius, relaxation_time
# truncated Gaussians
export TruncatedGaussianChain

end # module
