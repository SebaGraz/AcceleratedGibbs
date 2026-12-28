# Relaxation time of AG, DS-AG (deterministic scan) and RS-AG (random scan) against the
# condition number κ on the Gaussian test targets, d = 20 (figure of the supplement on
# the alternative scan orders).
#
# The three samplers use the same coordinate update, with h = 5/√ℓ and γ = 2√m (m, ℓ the
# extreme eigenvalues of Q̄), and differ in the scan only (see src/gaussian_samplers.jl).
# For each precision case, η and repetition (the Haar rotations of
# relaxation_time_vs_kappa.jl) the script records ρ, the spectral radius of the
# autoregressive matrix of one sweep, and T_rel = 1/(1 - ρ). For RS-AG, which is a mixture
# of autoregressions, ρ is that of its mean matrix Ā = (1/d) Σ_i M_i(h), per coordinate
# update, and T_rel = 1/(1 - ρ^d) in sweeps is a lower bound. In closed form: no chain is
# simulated.
#
# The figure is drawn against κ = ℓ/m (each point at the mean over the repetitions of its
# η), for κ above 10, with gray guides ∝ κ^{1/2} through AG, ∝ κ through RS-AG and, in
# case 2, ∝ κ^{3/2} through DS-AG.
#
#   julia gaussian_targets/scan_orders_relaxation_time.jl        # compute (a few seconds) and plot
#   julia gaussian_targets/scan_orders_relaxation_time.jl plot   # plot from the CSV
#
# Writes results/gaussian_targets/scan_orders_relaxation_time.csv and
# scan_orders_trel.{pdf,png}.

include(joinpath(@__DIR__, "..", "utils", "gaussian_numerics.jl"))

const RESULTS_DIR = results_dir("gaussian_targets")
const SCAN_CSV = joinpath(RESULTS_DIR, "scan_orders_relaxation_time.csv")
const SCAN_FIGURE = joinpath(RESULTS_DIR, "scan_orders_trel")
const SCAN_D = 20
const SCAN_ETAS = [4.0, 16.0, 64.0, 256.0, 1024.0, 2048.0, 4096.0, 8192.0]
const SCAN_REPETITIONS = 10
const SCAN_SEED = 2026
const SCAN_KAPPA_MIN = 10
const SCAN_ALGORITHMS = ("AG", "DS-AG", "RS-AG")
# Guides ∝ κ^exponent: (exponent, sampler it goes through at the largest κ, linestyle);
# κ^{3/2} in case 2 only.
const SCAN_GUIDES = ((0.5, "AG", :dot), (1.0, "RS-AG", :dash), (1.5, "DS-AG", :dashdot))
guides_of_case(case) = case === :all_long_but_one ? SCAN_GUIDES : SCAN_GUIDES[1:2]

"""ρ and relaxation time per sweep of the three scans on the target of one (case, η, repetition)."""
function scan_task(case::Symbol, case_index::Int, η::Float64, η_index::Int, repetition::Int)
    d = SCAN_D
    seed = rotation_seed(SCAN_SEED, case_index, η_index, repetition)
    Q, Σ½ = rotated_target(case, d, η, seed)
    m, ℓ = normalized_spectrum(Q)
    γ, h = 2sqrt(m), ag_step_size(ℓ)
    Σ½z = velocity_sqrt_covariance(Σ½)
    radius(S) = spectral_radius(whitened_ar_matrix(ar_matrix(S, Q), Σ½z))
    # (sampler, ρ of its matrix, coordinate updates of that matrix per sweep)
    rows = (("AG", radius(AG(h, γ)), 1), ("DS-AG", radius(DSAG(h, γ)), 1), ("RS-AG", radius(RSAG(h, γ)), d))
    return [(; covariance_case = String(case), eta = η, repetition, algorithm, dimension = d,
             step_size = h, gamma = γ, m_bar = m, ell_bar = ℓ, kappa = ℓ / m, rotation_seed = seed,
             rho = ρ, matrices_per_sweep = n, relaxation_time = relaxation_time(ρ^n))
            for (algorithm, ρ, n) in rows]
end

function run_scan_orders()
    tasks = [(case, case_index, η, η_index, repetition)
             for (case_index, case) in enumerate(COVARIANCE_CASES)
             for (η_index, η) in enumerate(SCAN_ETAS) for repetition in 1:SCAN_REPETITIONS]
    elapsed = @elapsed results = DataFrame(reduce(vcat, [scan_task(t...) for t in tasks]))
    CSV.write(SCAN_CSV, results)
    @printf("Finished %d targets in %.1f s\nSaved %s\n", length(tasks), elapsed, SCAN_CSV)
    return results
end

function plot_scan_orders(results = CSV.read(SCAN_CSV, DataFrame))
    all_points = sort!(combine(groupby(results, [:covariance_case, :algorithm, :eta]),
                               :kappa => mean => :kappa, :relaxation_time => mean => :mean,
                               :relaxation_time => minimum => :min, :relaxation_time => maximum => :max),
                       [:covariance_case, :algorithm, :kappa])
    summary = filter(:kappa => >(SCAN_KAPPA_MIN), all_points)
    ylims = (minimum(summary.min) / 2, maximum(summary.max) * 2)
    y_ticks = decade_ticks(ylims...)
    panels = map(enumerate(COVARIANCE_CASES)) do (case_index, case)
        of(algorithm) = filter(r -> r.covariance_case == String(case) && r.algorithm == algorithm, summary)
        κs = of("AG").kappa
        x_ticks = decade_ticks(κs[1] / 1.25, 1.25κs[end])
        panel = plot(; title = case_title(case_index, case), xlabel = L"\kappa",
                     ylabel = case_index == 1 ? L"T_{rel}" : "", xscale = :log10, yscale = :log10,
                     xticks = (x_ticks, [latexstring("10^{", round(Int, log10(x)), "}") for x in x_ticks]),
                     yticks = (y_ticks, case_index == 1 ?
                               [latexstring("10^{", round(Int, log10(y)), "}") for y in y_ticks] :
                               fill("", length(y_ticks))),
                     ylims, legend = case_index == 1 ? :topleft : false, framestyle = :box, grid = true,
                     gridalpha = 0.15, minorgrid = false, titlefontsize = 12, guidefontsize = 12,
                     tickfontsize = 9, legendfontsize = 9)
        for algorithm in SCAN_ALGORITHMS
            s = of(algorithm)
            plot!(panel, s.kappa, s.mean; ribbon = (s.mean .- s.min, s.max .- s.mean),
                  fillalpha = BAND_ALPHA, label = algorithm, color = SAMPLER_COLORS[algorithm],
                  marker = SAMPLER_MARKERS[algorithm], markersize = 5, markerstrokewidth = 0,
                  linewidth = 2, SOLID_STYLE...)
        end
        guides = guides_of_case(case)
        for (exponent, algorithm, linestyle) in guides
            s = of(algorithm)
            plot!(panel, s.kappa, s.mean[end] .* (s.kappa ./ s.kappa[end]) .^ exponent;
                  label = slope_label(exponent), linestyle, GUIDE_STYLE...)
        end
        # The legend of the first panel has no κ^{3/2}: case 2 gets its own, with that guide only.
        if case_index != 1 && length(guides) == 3
            plot!(panel; legend = :topleft)
            for series in panel.series_list
                series[:label] == slope_label(1.5) || (series[:label] = "")
            end
        end
        panel
    end
    figure = plot(panels...; layout = (1, 3), size = (1500, 450), left_margin = 7Plots.mm,
                  bottom_margin = 9Plots.mm, top_margin = 2Plots.mm, background_color = :white)
    save_figure(figure, SCAN_FIGURE)
    for case in COVARIANCE_CASES, algorithm in SCAN_ALGORITHMS
        s = filter(r -> r.covariance_case == String(case) && r.algorithm == algorithm, all_points)
        @printf("%-17s %-5s  T_rel from %.1f (κ = %.0f) to %.1f (κ = %.0f), slope in κ over the last three points %.2f\n",
                case, algorithm, s.mean[1], s.kappa[1], s.mean[end], s.kappa[end],
                loglog_slope(s.kappa[(end - 2):end], s.mean[(end - 2):end]))
    end
    return figure
end

if abspath(PROGRAM_FILE) == @__FILE__
    plot_scan_orders("plot" in ARGS ? CSV.read(SCAN_CSV, DataFrame) : run_scan_orders())
end
