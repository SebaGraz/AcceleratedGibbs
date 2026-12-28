# GS and AG on Gaussian targets truncated to the positive orthant: convergence time
# î_{1.01} and worst integrated autocorrelation time against the condition number κ
# (left panel of the figure of the simulation studies in the main text, and the full
# figure of the supplement).
#
# Targets: N(0, Q⁻¹) restricted to {x_i ≥ 0}, in dimension d = 48, Q = H diag(λ) H' with H
# a normalised Hadamard matrix (Paley construction: d - 1 must be a prime ≡ 3 mod 4, so
# d = 20, 24, 32, 44, 48, 60, …) and the smallest eigenvalue 1/η on the column
# (1, …, 1)/√d, for the three precision cases and η = 4, 4², …, 4⁸. Q has constant
# diagonal, so κ(Q̄) = η. AG is tuned on the Gaussian before truncation: γ = 2√m(Q̄) and
# h = 5/√ℓ(Q̄); no pilot run. Every chain starts at x = (1, …, 1) (AG: v ~ N(0, I)). The
# monitored functions are r'x, r = (1, …, 1)/√d the longest direction, and x'Qx.
#
# One repetition = 5 chains. Each (case, η, sampler) has `--reps` (8) independent
# repetitions, and their common run length N is set by a stopping rule:
#   1. the 5 chains of each repetition run until its convergence time î_{1.01} is known: the
#      first n of the grid (geometric, ratio 1.02, from 100) with R̂(n) < 1.01 for both
#      functions, R̂(n) the rank-normalised split R̂ of the sweeps n÷2 + 1, …, n;
#   2. all chains then run on to N = max(3 max î_{1.01}, 10⁴), the maximum over the
#      repetitions: the shortest run at which the burn-in N/3 covers the convergence time
#      of every repetition (one number per target, fixed before the IACTs are looked at);
#   3. the integrated autocorrelation time N_kept/ESS of each function is computed from the
#      last 2N/3 sweeps of each chain, ESS by overlapping batch means with batches of
#      N_kept/8 sweeps.
# Drawn: one faint line per repetition and their median in bold, for î_{1.01} and for the
# worst IACT (the function with the larger mean over the repetitions; the value of a
# repetition is the mean over its 5 chains), with gray guides ∝ κ^{1/2} through AG and ∝ κ
# through GS.
#
#   julia -t 8 truncated_gaussians/truncated_gaussians.jl [--d=48] [--reps=8] [--kappas=4,16,…]
#   julia truncated_gaussians/truncated_gaussians.jl plot [--d=48] [--kappa-min=64]
#
# The whole run takes about 1.7 hours with 8 threads. A (case, η, sampler) already in the
# result file is not run again, so an interrupted run can be relaunched. The figure starts
# at κ = `--kappa-min` (64 by default) and has the powers of ten as ticks of κ.
#
# Writes results/truncated_gaussians/truncated_gaussians_d<d>_{repetitions,chains}.csv, the
# figure of the supplement truncated_orthant_ess.{pdf,png}, the panel of the main text
# sim_highlight_truncated.{pdf,png} (case 1, î_{1.01}) and summary_d<d>.txt.

include(joinpath(@__DIR__, "..", "utils", "gaussian_numerics.jl"))

const TRUNC_RHAT = 1.01                                     # threshold of î_{1.01}
const TRUNC_KAPPAS = 4.0 .^ (1:8)
const TRUNC_ALGORITHMS = ("AG", "GS")
const R_DIR = results_dir("truncated_gaussians")
const R_D = parse(Int, option("d", "48"))
const R_REPS = parse(Int, option("reps", "8"))
const R_KAPPAS = option("kappas", "") == "" ? TRUNC_KAPPAS : parse.(Float64, split(option("kappas", ""), ","))
const R_KAPPA_MIN = parse(Float64, option("kappa-min", "64"))    # smallest κ of the figure
const R_CHAINS = 5
const R_FACTOR = 3                                          # N = R_FACTOR × largest î_{1.01}
const R_N_MIN = 10_000
const R_BATCHES = 8                                         # OBM batch = kept sweeps ÷ R_BATCHES
const R_SEED = 4_800_000_000
const R_STEM = joinpath(R_DIR, "truncated_gaussians_d$(R_D)")
const R_FILES = (repetitions = R_STEM * "_repetitions.csv", chains = R_STEM * "_chains.csv")

"""Paley Hadamard matrix of order d (d - 1 a prime ≡ 3 mod 4), first column (1, …, 1)."""
function hadamard_paley(d::Int)
    q = d - 1
    q % 4 == 3 && all(q % p != 0 for p in 2:isqrt(q)) ||
        throw(ArgumentError("d - 1 must be a prime ≡ 3 (mod 4): d = 20, 24, 32, 44, 48, 60, …"))
    residues = Set(mod(k^2, q) for k in 1:(q - 1))
    χ(a) = mod(a, q) == 0 ? 0 : mod(a, q) in residues ? 1 : -1
    J = [χ(j - i) for i in 0:(q - 1), j in 0:(q - 1)]
    H = Matrix{Float64}(I, q + 1, q + 1) + [0 ones(1, q); -ones(q, 1) J]
    H = Diagonal(sign.(H[:, 1])) * H
    H' * H ≈ (q + 1) * I || error("not a Hadamard matrix")
    return H
end

"""
    orthant_target(case, d, η) -> (Q, E, λ)

Precision `Q = E diag(λ) E'` and its eigenvectors (columns of `E`, the normalised Hadamard
matrix) for one case; `λ` is ordered as the columns of `E`, with the smallest eigenvalue
on the all-ones column.
"""
function orthant_target(case::Symbol, d::Int, κ::Float64)
    E = hadamard_paley(d) ./ sqrt(d)
    λ = reverse(precision_eigenvalues(case, d, κ))
    return Matrix(Symmetric(E * Diagonal(λ) * E')), E, λ
end

mutable struct GrowingChain
    S::TruncatedGaussianChain
    rng::Xoshiro
    X::Matrix{Float32}                                      # row n: r'x, x'Qx after sweep n
    n::Int
end

"""Run the chain up to sweep `L` (no-op if it is already there)."""
function extend!(c::GrowingChain, r::Vector{Float64}, L::Int)
    L <= c.n && return c
    if L > size(c.X, 1)
        X = Matrix{Float32}(undef, L, 2)
        copyto!(view(X, 1:c.n, :), view(c.X, 1:c.n, :))
        c.X = X
    end
    S, rng, X = c.S, c.rng, c.X
    for n in (c.n + 1):L
        sweep!(S, rng)
        n % 1000 == 0 && refresh!(S)                        # guard against drift of the cache
        X[n, 1] = dot(r, S.x)
        X[n, 2] = dot(S.x, S.g)
    end
    c.n = L
    return c
end

grid_point(k::Int) = round(Int, 100 * 1.02^k)               # the points of `rhat_grid`
const R_RHAT_SLOTS = Base.Semaphore(4)                      # long windows: the ranks take memory

"""
Convergence time of one repetition: its chains run to lengths L, 2L, 4L, … until both
functions have passed (at most `cap` sweeps). Returns the first n with R̂(n) < 1.01 of
each function (`Inf`: none within the cap).
"""
function find_convergence!(chains, r, κ, a)
    cap = max(200_000, round(Int, a == "GS" ? 400κ : 4000sqrt(κ)))
    L = min(cap, max(2000, round(Int, a == "GS" ? 4κ : 20sqrt(κ))))
    first_below, next = fill(Inf, 2), zeros(Int, 2)
    while true
        @sync for c in chains
            Threads.@spawn extend!(c, r, L)
        end
        check(j) = while grid_point(next[j]) <= L
            n = grid_point(next[j])
            next[j] += 1
            R = rhat(reduce(hcat, [view(c.X, (n ÷ 2 + 1):n, j) for c in chains]))
            isfinite(R) && R < TRUNC_RHAT && (first_below[j] = n; break)
        end
        for j in 1:2
            isfinite(first_below[j]) && continue
            L > 400_000 ? Base.acquire(() -> check(j), R_RHAT_SLOTS) : check(j)
        end
        (all(isfinite, first_below) || L >= cap) && break
        L = min(cap, 2L)
    end
    return first_below
end

"""
All the repetitions of one (case, κ, sampler) under the stopping rule. Returns the rows of
the repetitions and of the chains.
"""
function run_target(case, ci, κ, κi, a; d = R_D)
    t0 = time()
    Q, E, λ = orthant_target(case, d, κ)
    m, ℓ = normalized_spectrum(Q)
    γ, h = 2sqrt(m), ag_step_size(ℓ)
    r = E[:, argmin(λ)]
    ai = findfirst(==(a), TRUNC_ALGORITHMS)
    chains = [map(1:R_CHAINS) do c
                  rng = Xoshiro(R_SEED + 10^7 * ci + 10^5 * κi + 10^3 * rep + 10 * c + ai)
                  # (the velocity is drawn for GS too, which does not use it: one stream per chain)
                  S = TruncatedGaussianChain(a == "GS" ? GS() : AG(h, γ), Q, ones(d); v = randn(rng, d))
                  GrowingChain(S, rng, Matrix{Float32}(undef, 0, 2), 0)
              end for rep in 1:R_REPS]
    # 1. Convergence time of every repetition.
    first_below = Vector{Vector{Float64}}(undef, R_REPS)
    @sync for rep in 1:R_REPS
        Threads.@spawn first_below[rep] = find_convergence!(chains[rep], r, κ, a)
    end
    î = maximum.(first_below)
    # 2. Common run length (a repetition without R̂ < 1.01 within the cap: the longest chain).
    N = all(isfinite, î) ? max(R_FACTOR * Int(maximum(î)), R_N_MIN) : maximum(c.n for g in chains for c in g)
    @sync for g in chains, c in g
        Threads.@spawn extend!(c, r, N)
    end
    # 3. IACT of each function from the last 2N/3 sweeps of each chain.
    burn = N ÷ 3
    kept = N - burn
    batch = max(2, kept ÷ R_BATCHES)
    stats = [Vector{Any}(undef, R_CHAINS) for _ in 1:R_REPS]
    @sync for rep in 1:R_REPS, c in 1:R_CHAINS
        Threads.@spawn begin
            x = [Float64.(view(chains[rep][c].X, (burn + 1):N, j)) for j in 1:2]
            ess = [overlapping_batch_means_ess(v; batch_length = batch) for v in x]
            stats[rep][c] = (design = "hadamard", covariance_case = String(case), kappa = κ, algorithm = a,
                             dimension = d, repetition = rep, chain = c, sweeps = N, burn, batch,
                             iact_long = kept / ess[1], iact_quadratic = kept / ess[2],
                             mean_long = mean(x[1]), mean_quadratic = mean(x[2]))
        end
    end
    seconds = time() - t0
    rows = [(design = "hadamard", covariance_case = String(case), kappa = κ, algorithm = a, dimension = d,
             repetition = rep, chains = R_CHAINS, step_size = h, gamma = γ, m_bar = m, ell_bar = ℓ,
             threshold = TRUNC_RHAT, i_long = first_below[rep][1], i_quadratic = first_below[rep][2],
             i_1_01 = î[rep], sweeps = N, burn, batch, iact_long = mean(x.iact_long for x in stats[rep]),
             iact_quadratic = mean(x.iact_quadratic for x in stats[rep]),
             mean_long = mean(x.mean_long for x in stats[rep]),
             mean_quadratic = mean(x.mean_quadratic for x in stats[rep]), seconds) for rep in 1:R_REPS]
    return rows, reduce(vcat, stats)
end

function run_repeated()
    done = Set{Tuple{String,Float64,String}}()
    if isfile(R_FILES.repetitions)
        T = CSV.read(R_FILES.repetitions, DataFrame; types = Dict(:covariance_case => String, :algorithm => String))
        union!(done, zip(T.covariance_case, T.kappa, T.algorithm))
    end
    tasks = [(case, ci, κ, findfirst(==(κ), TRUNC_KAPPAS), a)
             for (ci, case) in enumerate(COVARIANCE_CASES) for κ in R_KAPPAS for a in TRUNC_ALGORITHMS
             if !((String(case), κ, a) in done)]
    isempty(tasks) && return println("nothing to run: all targets are in ", R_FILES.repetitions)
    sort!(tasks; by = t -> -(t[5] == "GS" ? t[3] : 10sqrt(t[3])))       # longest first
    @printf("d = %d: %d targets × samplers, %d repetitions of %d chains each, %d threads\n", R_D, length(tasks),
            R_REPS, R_CHAINS, Threads.nthreads())
    flush(stdout)
    t0 = time()
    for (case, ci, κ, κi, a) in tasks                        # one at a time: its chains use all threads
        rows, chain_rows = run_target(case, ci, κ, κi, a)
        CSV.write(R_FILES.repetitions, DataFrame(rows); append = isfile(R_FILES.repetitions))
        CSV.write(R_FILES.chains, DataFrame(chain_rows); append = isfile(R_FILES.chains))
        î = [x.i_1_01 for x in rows]
        @printf("[%5.1f min] %-17s κ = %5d %-7s î_1.01 = %8.0f [%.0f, %.0f], N = %8d, IACT r'x %.4g, x'Qx %.4g, %.0f s\n",
                (time() - t0) / 60, case, Int(κ), a, geomean(î), minimum(î), maximum(î), rows[1].sweeps,
                mean(x.iact_long for x in rows), mean(x.iact_quadratic for x in rows), rows[1].seconds)
        flush(stdout)
    end
    @printf("Finished in %.1f min\n", (time() - t0) / 60)
end

geomean(v) = exp(mean(log.(v)))

function plot_repeated()
    R = CSV.read(R_FILES.repetitions, DataFrame; types = Dict(:covariance_case => String, :algorithm => String))
    R.eta = R.kappa
    R.kappa = round.(R.ell_bar ./ R.m_bar; sigdigits = 8)   # κ(Q̄), equal to the η of the design
    cell = [:covariance_case, :algorithm, :kappa]
    # Worst IACT: the function with the larger mean over the repetitions; one value per repetition.
    transform!(groupby(R, cell),
               [:iact_long, :iact_quadratic] => ((l, q) -> mean(l) >= mean(q) ? l : q) => :iact_worst,
               [:iact_long, :iact_quadratic] =>
                   ((l, q) -> fill(mean(l) >= mean(q) ? "r'x" : "x'Qx", length(l))) => :worst_function)
    # One faint line per repetition, and the median over the repetitions in bold. The figure
    # has the κ from `--kappa-min` on (F), with the powers of ten in their range as ticks.
    F = R[R.kappa .>= R_KAPPA_MIN * (1 - 1e-6), :]
    kappas = sort(unique(F.kappa))
    κ_ticks = [10.0^e for e in ceil(Int, log10(first(kappas))):floor(Int, log10(last(kappas)))]
    of(case, a) = F[(F.covariance_case .== String(case)) .& (F.algorithm .== a), :]
    med(case, a, column) = (g = sort(combine(groupby(of(case, a), :kappa), column => median => :y), :kappa);
                            g[isfinite.(g.y), :])
    ROWS = ((:i_1_01, L"\hat{i}_{1.01} \mathrm{\ (sweeps)}"), (:iact_worst, L"\mathrm{worst\ IACT\ (sweeps)}"))
    # One panel of the figure. `alone`: drawn by itself (title naming the experiment, label of
    # κ, legend, the fonts of the panel of the simulated matrix factorization, and the range of
    # its own values, with a tick at every power of ten, instead of the range of the row).
    function panel(row, ci; alone = false)
        column, ylabel = ROWS[row]
        case = COVARIANCE_CASES[ci]
        values = filter(isfinite, (alone ? F[F.covariance_case .== String(case), :] : F)[!, column])
        lims = (minimum(values) / 2, maximum(values) * 2)
        yticks = alone ? [10.0^e for e in ceil(Int, log10(lims[1])):floor(Int, log10(lims[2]))] : :auto
        fonts = alone ? (titlefontsize = 12, guidefontsize = 11, tickfontsize = 9, legendfontsize = 8) :
                (titlefontsize = 11, guidefontsize = 11)
        p = plot(; title = alone ? "Truncated Gaussians, case $ci" :
                           row == 1 ? case_title(ci, case) : "",
                 xlabel = alone || row == length(ROWS) ? L"\kappa" : "", ylabel = alone || ci == 1 ? ylabel : "",
                 xscale = :log10, yscale = :log10, xticks = κ_ticks, ylims = lims, yticks,
                 legend = alone || (row == 1 && ci == 1) ? :topleft : false, framestyle = :box, grid = true,
                 gridalpha = 0.15, minorgrid = false, fonts...)
        for a in TRUNC_ALGORITHMS
            for h in groupby(of(case, a), :repetition)
                h = sort(h[isfinite.(h[!, column]), :], :kappa)
                isempty(h) || plot!(p, h.kappa, h[!, column]; color = SAMPLER_COLORS[a], linewidth = 1,
                                    linealpha = 0.3, label = "")
            end
            t = med(case, a, column)
            isempty(t) || plot!(p, t.kappa, t.y; color = SAMPLER_COLORS[a], marker = SAMPLER_MARKERS[a],
                                markersize = 4.5, markerstrokewidth = 0, linewidth = 2.4, label = a)
        end
        for (e, a) in ((0.5, "AG"), (1, "GS"))
            t = med(case, a, column)
            isempty(t) || plot!(p, t.kappa, t.y[end] .* (t.kappa ./ t.kappa[end]) .^ e; label = slope_label(e),
                                linestyle = e == 0.5 ? :dash : :dot, GUIDE_STYLE...)
        end
        return p
    end
    panels = [panel(row, ci) for row in eachindex(ROWS) for ci in eachindex(COVARIANCE_CASES)]
    figure = plot(panels...; layout = (length(ROWS), length(COVARIANCE_CASES)), size = (1500, 580),
                  left_margin = 7Plots.mm, bottom_margin = 5Plots.mm, top_margin = 1.5Plots.mm,
                  background_color = :white)
    save_figure(figure, joinpath(R_DIR, "truncated_orthant_ess"))
    # The top left panel alone: the left half of the figure of the main text.
    highlight = plot(panel(1, 1; alone = true); size = (500, 320), left_margin = 4Plots.mm,
                     bottom_margin = 3Plots.mm, background_color = :white)
    save_figure(highlight, joinpath(R_DIR, "sim_highlight_truncated"))

    S = combine(groupby(R, cell), nrow => :reps, :i_1_01 => (v -> count(!isfinite, v)) => :not_converged,
                :i_1_01 => median => :i, :i_1_01 => (v -> std(log10.(v))) => :i_sd, :i_1_01 => minimum => :i_min,
                :i_1_01 => maximum => :i_max, :iact_worst => median => :iact, :iact_worst => minimum => :iact_min,
                :iact_worst => maximum => :iact_max, :worst_function => first => :worst_function,
                [:sweeps, :burn, :batch] => ((n, b, k) -> first(k)) => :batch, :sweeps => first => :sweeps, :mean_long => (v -> (maximum(v) - minimum(v)) / mean(v)) => :mean_range,
                :seconds => first => :seconds)
    pick(case, κ, a) = only(eachrow(S[(S.covariance_case .== String(case)) .& (S.kappa .== κ) .& (S.algorithm .== a), :]))
    kappas = sort(unique(S.kappa))
    open(joinpath(R_DIR, "summary_d$(R_D).txt"), "w") do file
        out(args...) = (println(args...); println(file, args...))
        out("d = $(R_D), $(maximum(S.reps)) repetitions of $(R_CHAINS) chains; N = max($(R_FACTOR) × largest î_1.01, $(R_N_MIN)) per target; IACT from the last 2N/3 (OBM, batch = kept/$(R_BATCHES))")
        sum(S.not_converged) > 0 && out("WARNING: repetitions without R̂ < 1.01 within the cap: ", sum(S.not_converged))
        out(@sprintf("total: %.3g sweeps (all chains), %.1f min", R_CHAINS * sum(S.sweeps .* S.reps), sum(S.seconds) / 60))
        for case in COVARIANCE_CASES
            out("\n", case, ": î_1.01 median [min, max] over the repetitions (sd of log10); worst IACT median [min, max] (function)")
            for κ in kappas
                g, a = pick(case, κ, "GS"), pick(case, κ, "AG")
                out(@sprintf("  κ = %5d: î GS %8.0f [%8.0f, %8.0f] (%.2f)  AG %6.0f [%6.0f, %6.0f] (%.2f)  GS/AG %6.1f | IACT GS %8.4g [%8.4g, %8.4g] (%s)  AG %6.4g [%6.4g, %6.4g] (%s)  GS/AG %6.1f | batch/IACT GS %4.0f AG %4.0f",
                             Int(κ), g.i, g.i_min, g.i_max, g.i_sd, a.i, a.i_min, a.i_max, a.i_sd, g.i / a.i, g.iact, g.iact_min,
                             g.iact_max, g.worst_function, a.iact, a.iact_min, a.iact_max, a.worst_function,
                             g.iact / a.iact, g.batch / g.iact, a.batch / a.iact))
            end
            large = [κ for κ in kappas if κ >= 256]
            length(large) >= 2 && for a in TRUNC_ALGORITHMS
                t = [pick(case, κ, a) for κ in large]
                out(@sprintf("  %-3s slope of the medians against κ for κ ≥ 256: î_1.01 %.2f, worst IACT %.2f", a,
                             loglog_slope(large, [x.i for x in t]), loglog_slope(large, [x.iact for x in t])))
            end
            out(@sprintf("  largest spread of the mean of r'x between repetitions: %.1f%%",
                         100 * maximum(pick(case, κ, a).mean_range for κ in kappas for a in TRUNC_ALGORITHMS)))
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    "plot" in ARGS || run_repeated()
    plot_repeated()
end
