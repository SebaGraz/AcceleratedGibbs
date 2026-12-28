# Relaxation time of AG and GS against the condition number κ on the Gaussian test
# targets (figure of the section "Numerical illustration on quadratic potentials").
#
# For every precision case, η = 4, 4², …, 4⁷ and repetition, a Haar rotation R ∈ SO(d),
# d = 100, is drawn and the target is N(0, Q⁻¹), Q = R diag(λ) R' with λ in [1/η, 1]. For
# each sampler the script records ρ, the spectral radius of the autoregressive matrix of
# one sweep, and the relaxation time T_rel = 1/(1 - ρ). AG uses γ = 2√m and h = 5/√ℓ, with
# m and ℓ the extreme eigenvalues of Q̄ = D^{-1/2} Q D^{-1/2}. Everything is in closed
# form: no chain is simulated.
#
# The figure is drawn against κ = ℓ/m, the condition number of Q̄ (each point at the mean
# of κ over the repetitions of its η), for κ above 10.
#
#   julia gaussian_targets/relaxation_time_vs_kappa.jl        # compute (a few seconds) and plot
#   julia gaussian_targets/relaxation_time_vs_kappa.jl plot   # plot from the CSV
#
# Writes results/gaussian_targets/relaxation_time_vs_kappa.csv (one row per case, η,
# repetition and sampler) and scaling_rho_condition_number.{pdf,png}.

include(joinpath(@__DIR__, "..", "utils", "gaussian_numerics.jl"))

const RESULTS_DIR = results_dir("gaussian_targets")
const RHO_CSV = joinpath(RESULTS_DIR, "relaxation_time_vs_kappa.csv")
const RHO_FIGURE = joinpath(RESULTS_DIR, "scaling_rho_condition_number")
const RHO_D = 100
const RHO_ETAS = 4.0 .^ (1:7)
const RHO_REPETITIONS = 10
const RHO_SEED = 2026
const RHO_KAPPA_MIN = 10            # the figure starts at the first point with κ above it

"""ρ and relaxation time of AG and GS on the target of one (case, η, repetition)."""
function rho_task(case::Symbol, case_index::Int, η::Float64, η_index::Int, repetition::Int)
    seed = rotation_seed(RHO_SEED, case_index, η_index, repetition)
    Q, Σ½ = rotated_target(case, RHO_D, η, seed)
    m, ℓ = normalized_spectrum(Q)
    γ, h = 2sqrt(m), ag_step_size(ℓ)
    # whitened matrices: same spectrum, and symmetric for GS
    matrices = ("AG" => whitened_ar_matrix(ar_matrix(AG(h, γ), Q), velocity_sqrt_covariance(Σ½)),
                "GS" => whitened_ar_matrix(ar_matrix(GS(), Q), Σ½))
    return [(; covariance_case = String(case), eta = η, repetition, algorithm, dimension = RHO_D,
             step_size = h, gamma = γ, m_bar = m, ell_bar = ℓ, kappa = ℓ / m, rotation_seed = seed,
             rho = spectral_radius(Ã), relaxation_time = relaxation_time(spectral_radius(Ã)))
            for (algorithm, Ã) in matrices]
end

function run_scaling()
    tasks = [(case, case_index, Float64(η), η_index, repetition)
             for (case_index, case) in enumerate(COVARIANCE_CASES)
             for (η_index, η) in enumerate(RHO_ETAS) for repetition in 1:RHO_REPETITIONS]
    elapsed = @elapsed results = DataFrame(reduce(vcat, [rho_task(t...) for t in tasks]))
    CSV.write(RHO_CSV, results)
    @printf("Finished %d targets in %.1f s\nSaved %s\n", length(tasks), elapsed, RHO_CSV)
    return results
end

"""Mean, minimum and maximum of the relaxation time over the repetitions, at the mean κ of each η."""
function rho_summary(results)
    summary = combine(groupby(results, [:covariance_case, :algorithm, :eta]),
                      :kappa => mean => :kappa, :relaxation_time => mean => :mean,
                      :relaxation_time => minimum => :min, :relaxation_time => maximum => :max)
    return sort!(summary, [:covariance_case, :algorithm, :kappa])
end

function plot_scaling(results = CSV.read(RHO_CSV, DataFrame))
    all_points = rho_summary(results)
    summary = filter(:kappa => >(RHO_KAPPA_MIN), all_points)
    ylims = (minimum(summary.min) / 2, maximum(summary.max) * 2)
    panels = map(enumerate(COVARIANCE_CASES)) do (case_index, case)
        panel = plot(; title = case_title(case_index, case), xlabel = L"\kappa",
                     ylabel = case_index == 1 ? L"T_{rel}" : "", xscale = :log10, yscale = :log10,
                     ylims, legend = case_index == 1 ? :topleft : false, framestyle = :box,
                     grid = true, gridalpha = 0.15, minorgrid = false, titlefontsize = 11,
                     guidefontsize = 15)
        of(algorithm) = filter(r -> r.covariance_case == String(case) && r.algorithm == algorithm, summary)
        for algorithm in ("AG", "GS")
            s = of(algorithm)
            plot!(panel, s.kappa, s.mean; ribbon = (s.mean .- s.min, s.max .- s.mean),
                  fillalpha = BAND_ALPHA, label = algorithm, color = SAMPLER_COLORS[algorithm],
                  marker = SAMPLER_MARKERS[algorithm], markersize = 5, markerstrokewidth = 0,
                  linewidth = 2, SOLID_STYLE...)
        end
        # gray guides through the mean of the sampler at the largest κ
        for (exponent, algorithm, linestyle) in ((0.5, "AG", :dash), (1, "GS", :dot))
            s = of(algorithm)
            plot!(panel, s.kappa, s.mean[end] .* (s.kappa ./ s.kappa[end]) .^ exponent;
                  label = slope_label(exponent), linestyle, GUIDE_STYLE...)
        end
        panel
    end
    figure = plot(panels...; layout = (1, length(panels)), size = (1500, 490),
                  plot_title = "Relaxation time of AG (γ = 2√m, h = 5/√ℓ) and GS, d = $(RHO_D)",
                  plot_titlefontsize = 13, left_margin = 7Plots.mm, bottom_margin = 9Plots.mm,
                  top_margin = 2Plots.mm, background_color = :white)
    save_figure(figure, RHO_FIGURE)
    for case in COVARIANCE_CASES, algorithm in ("AG", "GS")
        s = filter(r -> r.covariance_case == String(case) && r.algorithm == algorithm, all_points)
        @printf("%-17s %-2s  T_rel from %.1f (κ = %.0f) to %.1f (κ = %.0f), slope in κ over the last three points %.2f\n",
                case, algorithm, s.mean[1], s.kappa[1], s.mean[end], s.kappa[end],
                loglog_slope(s.kappa[(end - 2):end], s.mean[(end - 2):end]))
    end
    return figure
end

if abspath(PROGRAM_FILE) == @__FILE__
    plot_scaling("plot" in ARGS ? CSV.read(RHO_CSV, DataFrame) : run_scaling())
end
