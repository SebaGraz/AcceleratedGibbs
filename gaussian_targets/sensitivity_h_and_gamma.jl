# Relaxation time of AG against the step size h (first row) and against the friction γ
# (second row), one column per precision case, at d = 100 and η = 10⁴, with GS as a
# horizontal line (figure of the section on the tuning of h and γ).
#
#   first row,  h ∈ (0, 2π]:   AG with γ = 2√m ("AG" in the files) and AG with
#                              γh = 2κ^{-1/2}, that is γ = 2√(m/ℓ)/h ("AG-product");
#                              a dot at h = 5/√ℓ in the colour of the first curve.
#   second row, γ ∈ [10⁻³, 1]: AG with h = 5/√ℓ ("AG") and AG with h = π ("AG-pi"); a dot
#                              at γ = 2√m in the colour of the first curve and one at
#                              γ = c κ^{-1/2} in the colour of the second.
#
# m and ℓ are the extreme eigenvalues of Q̄ and κ = ℓ/m. The constant c is the integer in
# `DOT_CONSTANTS` for which c κ^{-1/2} is closest, in the worst case over the three cases,
# to the minimiser of the mean curve with h = π (`choose_dot_constant`; the comparison is
# printed). For each case and repetition (ten per case) a Haar rotation is drawn and
# reused for every h and γ. In closed form from the autoregressive matrix of one sweep;
# no chain is simulated.
#
#   julia -t 8 gaussian_targets/sensitivity_h_and_gamma.jl         # compute and plot (≈ 1 min)
#   julia gaussian_targets/sensitivity_h_and_gamma.jl plot         # plot from the CSVs
#
# Writes results/gaussian_targets/sensitivity_{h,gamma,gs}_d100_eta10000.csv and
# sensitivity_h_and_gamma.{pdf,png}.

include(joinpath(@__DIR__, "..", "utils", "gaussian_numerics.jl"))

const RESULTS_DIR = results_dir("gaussian_targets")
const SENSITIVITY_D = 100
const SENSITIVITY_ETA = 1e4
const SENSITIVITY_REPETITIONS = 10
const SENSITIVITY_SEED = 2027
# h = 2πk/200: the grid contains π/2, π, 3π/2 and 2π.
const H_VALUES = collect(2π .* (1:200) ./ 200)
const GAMMA_VALUES = exp10.(range(-3, 0; length = 200))
# γh of "AG-product" in the first row, in units of κ^{-1/2}.
const PRODUCT_CONSTANT = 2
# Candidate constants c for the dot at γ = c κ^{-1/2} of the second row.
const DOT_CONSTANTS = 1:8

sensitivity_csv(name) = joinpath(RESULTS_DIR,
    "sensitivity_$(name)_d$(SENSITIVITY_D)_eta$(Int(SENSITIVITY_ETA)).csv")
const PLOT_STEM = joinpath(RESULTS_DIR, "sensitivity_h_and_gamma")

const BLUE = SAMPLER_COLORS["AG"]
const RED = SAMPLER_COLORS["AG-2"]
# Curves of each row: key in the files => (legend label, colour).
const H_CURVES = ("AG" => ("AG (γ = 2√m)", BLUE),
                  "AG-product" => ("AG (γh = $(PRODUCT_CONSTANT)/√κ)", RED))
const GAMMA_CURVES = ("AG" => ("AG (h = 5/√ℓ)", BLUE),
                      "AG-pi" => ("AG (h = π)", RED))

"""
One (case, repetition) task: relaxation time of the two AG curves of each row
for every h in `H_VALUES` and every γ in `GAMMA_VALUES`, and that of GS. Returns
the rows of the three tables `(h, gamma, gibbs)`.
"""
function sensitivity_task(case::Symbol, case_index::Int, repetition::Int)
    seed = rotation_seed(SENSITIVITY_SEED, case_index, 0, repetition)
    Q, _ = rotated_target(case, SENSITIVITY_D, SENSITIVITY_ETA, seed)
    m, ℓ = normalized_spectrum(Q)
    common = (covariance_case = String(case), eta = SENSITIVITY_ETA,
              dimension = SENSITIVITY_D, repetition = repetition,
              rotation_seed = seed, m_bar = m, ell_bar = ℓ)
    row(algorithm, h, γ) =
        (; common..., algorithm, step_size = h, gamma = γ,
         relaxation_time = relaxation_time(AG(h, γ), Q))
    h_pairs = [(a, h) for a in first.(H_CURVES) for h in H_VALUES]
    γ_pairs = [(a, γ) for a in first.(GAMMA_CURVES) for γ in GAMMA_VALUES]
    h_rows = fetch.([Threads.@spawn row(a, h, a == "AG" ? 2sqrt(m) :
                                        PRODUCT_CONSTANT * sqrt(m / ℓ) / h)
                     for (a, h) in h_pairs])
    γ_rows = fetch.([Threads.@spawn row(a, a == "AG" ? ag_step_size(ℓ) : Float64(π), γ)
                     for (a, γ) in γ_pairs])
    gibbs = (; common..., algorithm = "GS", relaxation_time = relaxation_time(GS(), Q))
    return h_rows, γ_rows, gibbs
end

"""Compute the three tables and save them."""
function run_sensitivity()
    Threads.nthreads() > 1 && BLAS.set_num_threads(1)
    tasks = [(case, ci, r) for (ci, case) in enumerate(COVARIANCE_CASES)
             for r in 1:SENSITIVITY_REPETITIONS]
    elapsed = @elapsed results = [sensitivity_task(t...) for t in tasks]
    tables = (h = DataFrame(reduce(vcat, getindex.(results, 1))),
              gamma = DataFrame(reduce(vcat, getindex.(results, 2))),
              gs = DataFrame(getindex.(results, 3)))
    for name in keys(tables)
        CSV.write(sensitivity_csv(name), tables[name])
        println("Saved ", sensitivity_csv(name))
    end
    @printf("Finished in %.1f s\n", elapsed)
    return tables
end

read_sensitivity() =
    (; (name => CSV.read(sensitivity_csv(name), DataFrame) for name in (:h, :gamma, :gs))...)

"""Mean, minimum and maximum over the rotations of the relaxation time, by `x`."""
function rotation_summary(table::DataFrame, x::Symbol)
    summary = combine(groupby(table, [:covariance_case, :algorithm, x]),
                      :relaxation_time => mean => :mean,
                      :relaxation_time => minimum => :min,
                      :relaxation_time => maximum => :max)
    return sort!(summary, [:covariance_case, :algorithm, x])
end

case_rows(table, case) = filter(:covariance_case => ==(String(case)), table)
case_mean(f, table, case) = mean(f(r) for r in eachrow(case_rows(table, case)))

"""
The constant c in `DOT_CONSTANTS` for which γ = c κ^{-1/2} (κ = ℓ/m, mean over
the rotations) is closest to the minimiser of the mean curve with h = π, in the
worst case over the three precision cases and on the log scale. Prints, for
every c and case, the ratio of c κ^{-1/2} to the minimiser and the ratio of the
relaxation time at the grid point closest to c κ^{-1/2} to the minimum.
"""
function choose_dot_constant(γ_table::DataFrame; verbose::Bool = true)
    summary = rotation_summary(γ_table, :gamma)
    curves = map(COVARIANCE_CASES) do case
        s = filter(r -> r.covariance_case == String(case) &&
                        r.algorithm == "AG-pi", summary)
        unit = case_mean(r -> sqrt(r.m_bar / r.ell_bar), γ_table, case)   # κ^{-1/2}
        (γ = s.gamma, T = s.mean, unit = unit, i = argmin(s.mean))
    end
    if verbose
        println("AG with h = π: minimiser γ* of the mean curve and κ^{-1/2}")
        for (k, c) in enumerate(curves)
            @printf("  case %d: γ* = %.4f, T_rel(γ*) = %.1f, κ^{-1/2} = %.5f, γ*√κ = %.2f\n",
                    k, c.γ[c.i], c.T[c.i], c.unit, c.γ[c.i] / c.unit)
        end
        println("  c:  c κ^{-1/2}/γ* (cases 1-3) | T_rel(c κ^{-1/2})/T_rel(γ*) (cases 1-3)")
    end
    distances = map(DOT_CONSTANTS) do constant
        ratios = [constant * c.unit / c.γ[c.i] for c in curves]
        losses = [c.T[argmin(abs.(log.(c.γ ./ (constant * c.unit))))] / c.T[c.i]
                  for c in curves]
        verbose && @printf("  %d:  %5.2f %5.2f %5.2f | %6.2f %6.2f %6.2f\n",
                           constant, ratios..., losses...)
        maximum(abs.(log.(ratios)))
    end
    constant = DOT_CONSTANTS[argmin(distances)]
    verbose && println("  chosen c = $constant")
    return constant
end

# Vertical limits of the first row. Only the curves of case 2 leave the panel, next
# to h = 2π: γ = 2√m from h = 1.95π (up to 1.7·10⁶), γh = 2κ^{-1/2} from 1.99π (10⁸).
const H_YLIMS = (1e1, 1e6)

# The figure is 1500 × 580: its panels are ≈ 190 px high,
# against the ≈ 340 px for which `axis_dots!` places the dots.
const DOT_SCALE = 1.8

"""A dot on the horizontal axis with its legend entry (if `label` is not empty)."""
axis_dot!(panel, x, ylims, color; label = "", lift = 0) =
    axis_dots!(panel, [x], ylims; label, color, lift, outline = lift > 0, scale = DOT_SCALE)

"""
The panels of one row: mean over the rotations of the relaxation time against
`x` for the curves in `curves`, min-max range shaded, GS as a horizontal line;
`decorate!(panel, case, ylims)` adds the dots. The vertical limits are common
to the row: `ylims` if given (curves are cut at the frame), otherwise the range
of the curves with some room around it. The ticks of the ordinate, and so its
grid lines, are at the powers of ten.
"""
function row_panels(table::DataFrame, gibbs::DataFrame, x::Symbol, curves, decorate!;
                    titles::Bool, legend, low_margin = 4, ylims = nothing, axis...)
    summary = rotation_summary(table, x)
    T_gibbs = [case_mean(r -> r.relaxation_time, gibbs, case) for case in COVARIANCE_CASES]
    if ylims === nothing
        ylims = (minimum([summary.min; T_gibbs]) / low_margin,    # room for the dots
                 2 * maximum([summary.max; T_gibbs]))
    end
    return map(enumerate(COVARIANCE_CASES)) do (case_index, case)
        panel = plot(;
            title = titles ? case_title(case_index, case) : "",
            ylabel = case_index == 1 ? L"T_{rel}" : "",
            ylims = ylims, yscale = :log10,
            yticks = exp10.(ceil(Int, log10(ylims[1])):floor(Int, log10(ylims[2]))),
            legend = case_index == 1 ? legend : false,
            framestyle = :box, grid = true, gridalpha = 0.15,
            titlefontsize = 11, guidefontsize = 15, axis...)
        for (algorithm, (label, color)) in curves
            s = filter(r -> r.covariance_case == String(case) &&
                            r.algorithm == algorithm, summary)
            plot!(panel, s[!, x], s.mean;
                  ribbon = (s.mean .- s.min, s.max .- s.mean), fillalpha = 0.18,
                  label = label, color = color, linewidth = 2, SOLID_STYLE...)
        end
        hline!(panel, [T_gibbs[case_index]]; label = "GS",
               color = SAMPLER_COLORS["GS"], linestyle = :solid,
               linewidth = 2, SOLID_STYLE...)
        decorate!(panel, case, ylims)
        panel
    end
end

"""The figure of the paper, from the three tables."""
function plot_sensitivity(tables = read_sensitivity())
    constant = choose_dot_constant(tables.gamma)
    # First row: the dot at h = 5/√ℓ, named in the legend as the dots of the second row.
    function h_dots!(panel, case, ylims)
        x = case_mean(r -> ag_step_size(r.ell_bar), tables.h, case)
        axis_dot!(panel, x, ylims, BLUE; label = L"h = 5/\sqrt{\ell}")
    end
    # Second row: the dots at γ = 2√m and at γ = c κ^{-1/2}; the second is drawn
    # above the first where the two nearly coincide.
    function γ_dots!(panel, case, ylims)
        critical = case_mean(r -> 2sqrt(r.m_bar), tables.gamma, case)
        rule = constant * case_mean(r -> sqrt(r.m_bar / r.ell_bar), tables.gamma, case)
        axis_dot!(panel, critical, ylims, BLUE; label = L"\gamma = 2\sqrt{m}")
        axis_dot!(panel, rule, ylims, RED;
                  label = latexstring("\\gamma = ", constant == 1 ? "" : constant,
                                      "\\kappa^{-1/2}"),
                  lift = abs(log10(rule / critical)) < 0.08 ? 1 : 0)
    end
    panels = vcat(
        row_panels(tables.h, tables.gs, :step_size, H_CURVES, h_dots!;
                   titles = true, legend = :topleft, legend_columns = 3,
                   ylims = H_YLIMS,
                   xlabel = L"h", xlims = (0, 2π),
                   xticks = (0:π/2:2π, ["0", "π/2", "π", "3π/2", "2π"])),
        row_panels(tables.gamma, tables.gs, :gamma, GAMMA_CURVES, γ_dots!;
                   titles = false, legend = :topleft, legend_columns = 3,
                   xlabel = L"\gamma", xscale = :log10,
                   xlims = extrema(GAMMA_VALUES)))
    figure = plot(panels...; layout = (2, length(COVARIANCE_CASES)), size = (1500, 580),
                  plot_title = "Relaxation time of AG and GS as h varies (top) " *
                               "and as γ varies (bottom)",
                  plot_titlefontsize = 13, left_margin = 7Plots.mm,
                  bottom_margin = 6Plots.mm, top_margin = 2Plots.mm,
                  background_color = :white)
    save_figure(figure, PLOT_STEM)
    return figure
end

if abspath(PROGRAM_FILE) == @__FILE__
    plot_sensitivity("plot" in ARGS ? read_sensitivity() : run_sensitivity())
end
