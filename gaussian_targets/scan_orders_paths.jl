# Paths of DS-AG, RS-AG and AG on a three-dimensional Gaussian with two long directions
# (figure of the section "Alternative scan orders"; three panels, one file each).
#
# Target: N(0, Q̄⁻¹) with Q̄ = m I + (ℓ - m)/3 · 11ᵀ in d = 3, m = 10⁻³ and ℓ = 3 - 2m, so
# that Q̄ has unit diagonal, eigenvalue ℓ on (1, 1, 1) and m on the plane orthogonal to
# it (κ ≈ 3000). The three samplers use the coordinate update of AG with h = 5/√ℓ and
# γ = 2√m and differ in the scan only. Each runs for 2000 sweeps from the same point, at
# three standard deviations in that plane, and the same initial velocity; a dot marks the
# position after each sweep, projected on the plane, where the target is isotropic (gray
# circles: 1, 2 and 3 standard deviations). DS-AG turns around the mode, RS-AG diffuses,
# AG reaches the bulk and explores it.
#
#   julia gaussian_targets/scan_orders_paths.jl
#
# Writes results/gaussian_targets/scan_orders_3d_{DS,RS,AG}.{pdf,png} and prints the
# relaxation times of the three samplers (closed form; a lower bound for RS-AG).

include(joinpath(@__DIR__, "..", "utils", "gaussian_numerics.jl"))

const PATHS_M = 1e-3
const PATHS_SWEEPS = 2000
const PATHS_START_SD = 3.0
const PATHS_SEED = 3
# (file suffix, name, sampler type, stream of its random numbers)
const PATHS_SAMPLERS = (("DS", "DS-AG", DSAG, 1), ("RS", "RS-AG", RSAG, 3), ("AG", "AG", AG, 2))

function scan_orders_paths()
    d = 3
    ℓ = d - (d - 1) * PATHS_M
    Q̄ = PATHS_M .* Matrix(1.0I, d, d) .+ (ℓ - PATHS_M) / d
    h, γ = ag_step_size(ℓ), 2sqrt(PATHS_M)
    basis = [[1, -1, 0] ./ sqrt(2) [1, 1, -2] ./ sqrt(6)]      # plane orthogonal to (1, 1, 1)
    σ = 1 / sqrt(PATHS_M)                                         # sd of the target on it
    x0 = PATHS_START_SD * σ .* basis[:, 1]
    v0 = randn(Xoshiro(PATHS_SEED), d)                            # same initial velocity for all
    θ = range(0, 2π; length = 200)
    for (suffix, name, sampler, stream) in PATHS_SAMPLERS
        chain = GaussianChain(sampler(h, γ), Q̄, x0; v = v0)
        X = sample!(chain, PATHS_SWEEPS; rng = Xoshiro(100 * PATHS_SEED + stream))
        p = (basis' * hcat(x0, X')) ./ σ                          # start, then one column per sweep
        color = SAMPLER_COLORS[name]
        panel = plot(; aspect_ratio = :equal, xlims = (-3.6, 3.6), ylims = (-3.6, 3.6),
                     framestyle = :box, grid = false, ticks = false, legend = :topleft,
                     legendfontsize = 8, size = (238, 238), margin = 0.5Plots.mm,
                     background_color = :white)
        for r in (1, 2, 3)
            plot!(panel, r .* cos.(θ), r .* sin.(θ); color = :gray60, linewidth = 0.7, label = "")
        end
        plot!(panel, p[1, :], p[2, :]; color, linewidth = 0.4, linealpha = 0.35, label = "")
        scatter!(panel, p[1, :], p[2, :]; color, markersize = 1.5, markerstrokewidth = 0,
                 markeralpha = 0.6, label = "")
        plot!(panel, [NaN], [NaN]; color, linewidth = 2, marker = SAMPLER_MARKERS[name],
              markersize = 3, markerstrokewidth = 0, label = name)      # legend entry
        scatter!(panel, p[1, 1:1], p[2, 1:1]; color = :black, markersize = 4, markerstrokewidth = 0,
                 label = "")
        save_figure(panel, joinpath(results_dir("gaussian_targets"), "scan_orders_3d_" * suffix))
        @printf("%-5s final radius %.2f standard deviations, mean squared radius over the run %.2f\n",
                name, norm(p[:, end]), sum(abs2, p) / size(p, 2))
    end
    @printf("d = 3, m = %g (κ = %.0f), h = %.3f, γ = %.4f: T_rel AG %.1f, DS-AG %.1f, RS-AG ≥ %.1f sweeps\n",
            PATHS_M, ℓ / PATHS_M, h, γ, relaxation_time(AG(h, γ), Q̄), relaxation_time(DSAG(h, γ), Q̄),
            relaxation_time(RSAG(h, γ), Q̄))
end

if abspath(PROGRAM_FILE) == @__FILE__
    scan_orders_paths()
end
