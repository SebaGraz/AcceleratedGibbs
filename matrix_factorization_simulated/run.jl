# GS and AG on a rank-one matrix factorization with simulated data: convergence time
# î_{1.01} and worst integrated autocorrelation time against the size G of the problem
# (right panel of the figure of the simulation studies in the main text, and the full
# figure of the supplement).
#
# Model and data (model.jl): y_s ~ N(u_i v_j, 1/τ₀), u_i, v_j ~ N(0, 1), τ₀ ~ Gamma(1, 1),
# G users and G items, every pair observed with probability ϖ = 0.1 (Regime 1) or
# ϖ = 10/√G (Regime 2). For each regime and each G one dataset is simulated with τ₀ = 1
# (`simulate(regime, G; seed = G)`; the two regimes share the dataset of G = 10⁴, which is
# run once). Every chain starts at the true (u, v) and τ₀ = 1. The monitored functions are
# τ₀, ‖u‖²/G and ‖v‖²/G.
#
# Samplers: GS, and AG with h = π and γ = κ̂^{-1/2}, where κ̂ is the largest integrated
# autocorrelation time of GS over the monitored functions on that dataset. By default the
# values of κ̂ are those used for the figure of the paper, stored in kappa_hat_paper.csv
# (Regime 1: from a preliminary run of GS, 5 chains of 10⁵ sweeps; Regime 2: from the GS
# runs of this script). With `--kappa-hat=gs` they are computed from the GS runs of this
# script instead (the worst IACT of GS, mean over all its chains; a dataset without a GS
# run takes the log-log fit against G of those that have one).
#
# One repetition = 5 chains. Each (regime, G, sampler) has `--reps` (8) independent
# repetitions on the same dataset, and their common run length N is set by a stopping rule:
#   1. the chains run until the convergence time î_{1.01} of every repetition is known: the
#      first n of the grid (geometric, ratio 1.02, from 100) with R̂(n) < 1.01 for the three
#      functions, R̂(n) the rank-normalised split R̂ of the sweeps n÷2 + 1, …, n of its 5 chains;
#   2. all chains then run on to N = max(3 max î_{1.01}, 10⁴), the maximum over the
#      repetitions (one N per target, fixed before the IACTs are looked at);
#   3. the integrated autocorrelation time N_kept/ESS of each function is computed from the
#      last 2N/3 sweeps of each chain, ESS by overlapping batch means with batches of
#      N_kept/8 sweeps.
# The 5 chains of a repetition are advanced together (`Repetition`): one pass over the
# ratings serves the 5 chains, each with its own random numbers in the order of
# `MatrixSimModel.sweep!`, so every chain is the one that function would produce (checked in
# test/runtests.jl).
#
#   julia -t 8 matrix_factorization_simulated/run.jl [--regimes=1,2] [--sizes=100,…,10000]
#         [--samplers=GS,AG] [--reps=8] [--kappa-hat=paper] [--deadline=17:45] [--output=<folder>]
#   julia matrix_factorization_simulated/run.jl plot
#
# The whole run takes about 13 hours with 8 threads, almost all of it for G = 5000 and
# 10⁴ (`--sizes=100,200,500,1000,2000`: about 25 minutes). A target already in the result
# file is not run again, so an interrupted run can be relaunched. `--deadline=HH:MM` (local
# time): no sweep is run after that time; a target cut by the deadline keeps the
# convergence times found so far and has no IACT (`complete = false`).
#
# Writes results/matrix_factorization_simulated: repetitions.csv, chains.csv, kappa_hat_gs.csv
# (κ̂ from each GS run), the figure of the supplement mf_sim_iact.{pdf,png}, the panel of the
# main text sim_highlight_mf.{pdf,png} (Regime 1, î_{1.01}) and summary.txt.

include(joinpath(@__DIR__, "..", "utils", "setup.jl"))
using CSV, DataFrames, Dates, LaTeXStrings, LinearAlgebra, Plots, Printf, Random, Statistics
using AcceleratedGibbs: GS, AG, gauss_update, gamma_update
include(joinpath(ROOT, "utils", "diagnostics.jl"))
include(joinpath(ROOT, "utils", "plotting.jl"))
include(joinpath(@__DIR__, "model.jl"))
const PM = MatrixSimModel

const MODE = isempty(ARGS) || startswith(ARGS[1], "--") ? "run" : ARGS[1]
MODE in ("run", "plot", "none") || error("first argument: run or plot")
ints(s) = parse.(Int, split(s, ","))
const OUT = mkpath(abspath(option("output", joinpath(RESULTS_ROOT, "matrix_factorization_simulated"))))
const REGIMES = ints(option("regimes", "1,2"))
const SIZES = ints(option("sizes", "100,200,500,1000,2000,5000,10000"))
const METHODS = String.(split(option("samplers", "GS,AG"), ","))
const REPS = parse(Int, option("reps", "8"))
const CHAINS = 5
const FACTOR = 3                                            # N = FACTOR × largest î_{1.01}
const N_MIN = 10_000
const BATCHES = 8                                           # OBM batch = kept sweeps ÷ BATCHES
const RHAT = 1.01
const AG_H = Float64(π)
const NAMES = ["tau0", "u_sq", "v_sq"]
const REGIME2 = 10.0                                        # Regime 2: ϖ = REGIME2/√G
# Regime 2 has ϖ = 0.1 at G = (REGIME2/0.1)²: the dataset of Regime 1 (same seed), which is
# not run twice; the figure shows the Regime 1 results in both columns.
const SHARED_SIZE = round(Int, (REGIME2 / 0.1)^2)
const KAPPA_SOURCE = option("kappa-hat", "paper")
KAPPA_SOURCE in ("paper", "gs") || error("--kappa-hat must be paper or gs")
const KAPPA_PAPER = joinpath(@__DIR__, "kappa_hat_paper.csv")
const KAPPA_GS = joinpath(OUT, "kappa_hat_gs.csv")
const DEADLINE = (s = option("deadline", "");                # HH:MM, today or (if already past) tomorrow
                  d = s == "" ? Inf : (DateTime(today(), Time(s, "HH:MM")) - now()).value / 1000;
                  time() + (d > 0 ? d : d + 86400))
const FILES = (repetitions = joinpath(OUT, "repetitions.csv"), chains = joinpath(OUT, "chains.csv"))

say(args...) = (println(args...); flush(stdout))

# ---------------------------------------------------------------------------
# The chains of one repetition, advanced together
# ---------------------------------------------------------------------------

"""
C chains on the same dataset. `U[c, i]`: u_i of chain c (the C values of a coordinate are
contiguous, so a rating reads one cache line for all the chains). `X[n, j, c]`: function j
of chain c after sweep n.
"""
mutable struct Repetition{C}
    U::Matrix{Float64}
    V::Matrix{Float64}
    VU::Matrix{Float64}
    VV::Matrix{Float64}
    τ::Vector{Float64}
    vτ::Vector{Float64}
    A::Vector{Float64}
    B::Vector{Float64}
    rngs::Vector{Xoshiro}
    X::Array{Float64,3}
    n::Int
    bu::Vector{Float64}
    bv::Vector{Float64}
end

# One stream for the initial velocities of chain c (shared by GS and AG) and one per (sampler,
# chain), for repetition 0; the other repetitions shift them by 10¹⁰ rep.
sim_seed(r, I, m, c) = ((1 * 10 + 4) * 10 + r) * 10^7 + I * 100 + (m == "init" ? 0 : m == "GS" ? 1 : 2) * 10 + c
seed_of(r, I, m, c, rep) = sim_seed(r, I, m, c) + rep * 10^10

function Repetition(D::PM.PMFData, truth, r, I, m, rep; C::Int = CHAINS)
    states = [PM.PMFState(D, truth.u, truth.v, 1.0, Xoshiro(seed_of(r, I, "init", c, rep))) for c in 1:C]
    rows(f) = permutedims(reduce(hcat, [f(s) for s in states]))
    return Repetition{C}(rows(s -> s.u), rows(s -> s.v), rows(s -> s.vu), rows(s -> s.vv),
                         [s.τ0 for s in states], [s.vτ for s in states], [s.A for s in states],
                         [s.B for s in states], [Xoshiro(seed_of(r, I, m, c, rep)) for c in 1:C],
                         Array{Float64,3}(undef, 0, 3, C), 0, zeros(D.I1), zeros(D.I2))
end

@inline column(O::Matrix{Float64}, j, ::Val{C}) where {C} = ntuple(c -> @inbounds(O[c, j]), Val(C))

"""`MatrixSimModel.side_pass!` for the C chains: the sums over the ratings of a row are
accumulated for all the chains in one pass (same operations in the same order per chain)."""
function side_pass!(X::Matrix{Float64}, VEL::Matrix{Float64}, O::Matrix{Float64}, ptr, idx, ys,
                    R::Repetition{C}, S::Union{GS,AG}, coef) where {C}
    τ, rngs, A, B = R.τ, R.rngs, R.A, R.B
    fill!(A, 0.0)
    fill!(B, 0.0)
    @inbounds for i in axes(X, 2)
        s = t = ntuple(_ -> 0.0, Val(C))
        for k in ptr[i]:(ptr[i + 1] - 1)
            o, y = column(O, idx[k], Val(C)), ys[k]
            s = s .+ o .* o
            t = t .+ o .* y
        end
        for c in 1:C
            q = 1 + τ[c] * s[c]
            x, v = gauss_update(X[c, i], τ[c] * t[c] / q, q, VEL[c, i], S, coef, rngs[c])
            X[c, i], VEL[c, i] = x, v
            A[c] += x^2 * s[c]
            B[c] += x * t[c]
        end
    end
    return R
end

"""One forward–backward sweep of every chain: τ₀ (h), u (h/2), v (h), u (h/2)."""
function sweep!(R::Repetition{C}, D::PM.PMFData, S::Union{GS,AG}; c = 1.0, d0 = 1.0) where {C}
    half = S isa AG ? S.half : nothing
    full = S isa AG ? S.full : nothing
    for k in 1:C
        rss = D.sumy2 - 2 * R.B[k] + R.A[k]
        α, θ = c + D.N / 2, 1 / (1 / d0 + rss / 2)
        R.τ[k], R.vτ[k] = gamma_update(R.τ[k], α, θ, R.vτ[k], S, R.rngs[k])
    end
    side_pass!(R.U, R.VU, R.V, D.uptr, D.ucol, D.uy, R, S, half)
    side_pass!(R.V, R.VV, R.U, D.vptr, D.vrow, D.vy, R, S, full)
    side_pass!(R.U, R.VU, R.V, D.uptr, D.ucol, D.uy, R, S, half)
    return R
end

"""Store τ₀, ‖u‖²/I₁, ‖v‖²/I₂ of every chain in row `R.n` (as `MatrixSimModel.monitor`)."""
function record!(R::Repetition{C}) where {C}
    bu, bv, U, V, X, n = R.bu, R.bv, R.U, R.V, R.X, R.n
    @inbounds for c in 1:C
        for i in eachindex(bu)
            bu[i] = U[c, i]
        end
        for i in eachindex(bv)
            bv[i] = V[c, i]
        end
        X[n, 1, c], X[n, 2, c], X[n, 3, c] = R.τ[c], mean(abs2, bu), mean(abs2, bv)
    end
    return R
end

"""Run the chains up to sweep `L`; false if the deadline stopped them before."""
function extend!(R::Repetition{C}, D::PM.PMFData, S::Union{GS,AG}, L::Int) where {C}
    L <= R.n && return true
    if L > size(R.X, 1)
        X = Array{Float64,3}(undef, L, 3, C)
        copyto!(view(X, 1:R.n, :, :), view(R.X, 1:R.n, :, :))
        R.X = X
    end
    while R.n < L
        time() > DEADLINE && return false
        sweep!(R, D, S)
        R.n += 1
        record!(R)
    end
    return true
end

function advance!(reps, D, S, L)
    ok = fill(false, length(reps))
    @sync for (k, R) in enumerate(reps)
        Threads.@spawn ok[k] = extend!(R, D, S, L)
    end
    return all(ok)
end

grid_point(k::Int) = round(Int, 100 * 1.02^k)               # the points of `rhat_grid`

"""First n ≤ R.n of the grid with R̂(n) < 1.01, for the functions that have none yet."""
function check!(R::Repetition{C}, first_below, next) where {C}
    for j in 1:3
        isfinite(first_below[j]) && continue
        while grid_point(next[j]) <= R.n
            n = grid_point(next[j])
            next[j] += 1
            r = rhat(reduce(hcat, [view(R.X, (n ÷ 2 + 1):n, j, c) for c in 1:C]))
            isfinite(r) && r < RHAT && (first_below[j] = n; break)
        end
    end
    return first_below
end

# ---------------------------------------------------------------------------
# One target
# ---------------------------------------------------------------------------

target_name(r, I, m) = "regime$(r)_I$(I)_$(m)"

"""All the repetitions of one (regime, I, sampler) under the stopping rule: rows of the
repetitions and of the chains."""
function run_target(P, r, I, m, γ)
    t0 = time()
    D = P.D
    S = m == "GS" ? GS() : AG(AG_H, γ)
    reps = [Repetition(D, P.truth, r, I, m, rep) for rep in 0:(REPS - 1)]
    first_below, next = [fill(Inf, 3) for _ in reps], [zeros(Int, 3) for _ in reps]
    # 1. Convergence time of every repetition (all the chains are needed up to N anyway).
    L, complete = 1000, true
    progress(stage) = time() - t0 > 600 &&                   # long targets: a line per step
        say(@sprintf("    %s %s: %d sweeps, %d of %d repetitions converged, %.0f min", target_name(r, I, m), stage,
                     minimum(R.n for R in reps), count(f -> all(isfinite, f), first_below), REPS, (time() - t0) / 60))
    while true
        complete = advance!(reps, D, S, L)
        @sync for k in eachindex(reps)
            Threads.@spawn check!(reps[k], first_below[k], next[k])
        end
        progress("convergence")
        (!complete || all(f -> all(isfinite, f), first_below)) && break
        L = ceil(Int, 1.5L)
    end
    î = maximum.(first_below)
    # 2. Common run length.
    N = complete ? max(FACTOR * Int(maximum(î)), N_MIN) : minimum(R.n for R in reps)
    if complete
        for step in unique(round.(Int, range(maximum(R.n for R in reps), N; length = 9)))
            complete = advance!(reps, D, S, step)
            complete || break
            progress("to N = $N")
        end
    end
    complete || (N = minimum(R.n for R in reps))
    # 3. IACT of each function from the last 2N/3 sweeps of each chain.
    burn = N ÷ 3
    kept = N - burn
    batch = max(2, kept ÷ BATCHES)
    iact, means = fill(NaN, REPS, CHAINS, 3), fill(NaN, REPS, CHAINS, 3)
    complete && @sync for k in 1:REPS, c in 1:CHAINS
        Threads.@spawn for j in 1:3
            x = Vector(view(reps[k].X, (burn + 1):N, j, c))
            iact[k, c, j] = kept / overlapping_batch_means_ess(x; batch_length = batch)
            means[k, c, j] = mean(x)
        end
    end
    seconds = time() - t0
    common = (; regime = r, I, n = D.N, method = m, gamma = γ)
    # κ̂ from this GS run: its worst IACT, mean over all the chains.
    if complete && m == "GS"
        κ̂ = maximum(mean(iact[:, :, j]) for j in 1:3)
        CSV.write(KAPPA_GS, DataFrame(; regime = r, I, n = D.N, kappa_hat = κ̂, source = "GS"); append = isfile(KAPPA_GS))
    end
    rows = [(; common..., repetition = k - 1, chains = CHAINS, i_tau0 = first_below[k][1],
             i_u_sq = first_below[k][2], i_v_sq = first_below[k][3], i_1_01 = î[k], sweeps = N, burn, batch,
             complete, iact_tau0 = mean(iact[k, :, 1]), iact_u_sq = mean(iact[k, :, 2]),
             iact_v_sq = mean(iact[k, :, 3]), mean_tau0 = mean(means[k, :, 1]),
             mean_u_sq = mean(means[k, :, 2]), mean_v_sq = mean(means[k, :, 3]),
             reached = reps[k].n, seconds) for k in 1:REPS]
    chain_rows = [(; common..., repetition = k - 1, chain = c, sweeps = N, burn, batch, complete,
                   iact_tau0 = iact[k, c, 1], iact_u_sq = iact[k, c, 2], iact_v_sq = iact[k, c, 3],
                   mean_tau0 = means[k, c, 1], mean_u_sq = means[k, c, 2], mean_v_sq = means[k, c, 3])
                  for k in 1:REPS for c in 1:CHAINS]
    return rows, chain_rows
end

read_repetitions() = CSV.read(FILES.repetitions, DataFrame; types = Dict(:method => String, :complete => Bool))

# ---------------------------------------------------------------------------
# κ̂ of every dataset
# ---------------------------------------------------------------------------

"""
κ̂ of the datasets (regime, I, kappa_hat, source): the values of the paper
(kappa_hat_paper.csv) or, with `--kappa-hat=gs`, those of the GS runs of this script
("GS": the worst IACT of the run; "fit": the log-log fit against I of the others of the
regime, for a size without a GS run). The dataset shared by the two regimes has one κ̂.
"""
function kappa_table()
    types = Dict(:source => String)
    KAPPA_SOURCE == "paper" && return CSV.read(KAPPA_PAPER, DataFrame; types)[!, [:regime, :I, :kappa_hat, :source]]
    T = isfile(KAPPA_GS) ? CSV.read(KAPPA_GS, DataFrame; types)[!, [:regime, :I, :kappa_hat, :source]] :
        DataFrame(; regime = Int[], I = Int[], kappa_hat = Float64[], source = String[])
    for x in eachrow(T[(T.regime .== 1) .& (T.I .== SHARED_SIZE), :])
        push!(T, (2, x.I, x.kappa_hat, x.source))
    end
    return T
end

"""κ̂ used to tune AG at (r, I), or `nothing` if there is no GS run to take or fit it from."""
function kappa_hat(r, I)
    T = kappa_table()
    T = T[T.regime .== r, :]
    i = findfirst(==(I), T.I)
    i === nothing || return T.kappa_hat[i]
    KAPPA_SOURCE == "paper" && error("no κ̂ for regime $r, I = $I in $KAPPA_PAPER: use --kappa-hat=gs")
    G = T[T.source .== "GS", :]
    nrow(G) >= 2 || return nothing
    κ̂ = exp(mean(log.(G.kappa_hat)) + loglog_slope(G.I, G.kappa_hat) * (log(I) - mean(log.(G.I))))
    CSV.write(KAPPA_GS, DataFrame(; regime = r, I, n = 0, kappa_hat = κ̂, source = "fit"); append = isfile(KAPPA_GS))
    return κ̂
end

function run_repeated()
    done = Set{Tuple{Int,Int,String}}()
    if isfile(FILES.repetitions)
        T = read_repetitions()
        union!(done, zip(T.regime, T.I, T.method))
    end
    targets = [(; r, I, m) for r in REGIMES for I in SIZES for m in METHODS
               if !((r, I, m) in done) && !(r == 2 && I == SHARED_SIZE)]
    isempty(targets) && return say("nothing to run: all targets are in ", FILES.repetitions)
    # By size, GS before AG (with --kappa-hat=gs, AG is tuned with the κ̂ of the GS run of its dataset).
    sort!(targets; by = t -> (t.I, t.r, t.m == "GS" ? 0 : 1))
    say(@sprintf("%d targets, %d repetitions of %d chains each, %d threads%s", length(targets), REPS, CHAINS,
                 Threads.nthreads(), isfinite(DEADLINE) ? ", deadline " * option("deadline", "") : ""))
    t0 = time()
    data = Dict{Tuple{Int,Int},Any}()
    for t in targets
        time() > DEADLINE && (say("deadline: ", target_name(t.r, t.I, t.m), " not started"); continue)
        P = get!(data, (t.r, t.I)) do
            D, truth = PM.simulate(t.r, t.I; seed = t.I, regime2_scale = REGIME2)
            (; D, truth)
        end
        κ̂ = t.m == "GS" ? NaN : kappa_hat(t.r, t.I)
        κ̂ === nothing && (say("no κ̂ for ", target_name(t.r, t.I, t.m), ": not run"); continue)
        rows, chain_rows = run_target(P, t.r, t.I, t.m, κ̂^-0.5)
        CSV.write(FILES.repetitions, DataFrame(rows); append = isfile(FILES.repetitions))
        CSV.write(FILES.chains, DataFrame(chain_rows); append = isfile(FILES.chains))
        î = [x.i_1_01 for x in rows]
        x = first(rows)
        say(@sprintf("[%5.1f min] R%d I = %5d %-2s î_1.01 = %7.0f [%.0f, %.0f], N = %7d, IACT τ₀ %.3g, ‖u‖² %.3g, ‖v‖² %.3g, %.0f s%s",
                     (time() - t0) / 60, t.r, t.I, t.m, median(î), minimum(î), maximum(î), x.sweeps,
                     mean(y.iact_tau0 for y in rows), mean(y.iact_u_sq for y in rows),
                     mean(y.iact_v_sq for y in rows), x.seconds, x.complete ? "" : "  CUT BY THE DEADLINE"))
    end
    say(@sprintf("Finished in %.1f min", (time() - t0) / 60))
end

# ---------------------------------------------------------------------------
# Figure and summary
# ---------------------------------------------------------------------------

function plot_repeated()
    R = read_repetitions()
    R.run_regime = copy(R.regime)
    if !any((R.regime .== 2) .& (R.I .== SHARED_SIZE))      # same dataset: Regime 1 in both columns
        same = R[(R.regime .== 1) .& (R.I .== SHARED_SIZE), :]
        same.regime .= 2
        append!(R, same)
    end
    K = rename(kappa_table(), :kappa_hat => :iact_gibbs)
    cell = [:regime, :I, :method]
    # Worst IACT: the function with the largest mean over the repetitions; one value per repetition.
    R.iact_worst, R.worst_function = fill(NaN, nrow(R)), fill("", nrow(R))
    for g in groupby(R, cell)
        j = argmax([mean(g[!, Symbol("iact_", name)]) for name in NAMES])
        all(g.complete) || continue
        g.iact_worst .= g[!, Symbol("iact_", NAMES[j])]
        g.worst_function .= NAMES[j]
    end
    regimes, sizes = sort(unique(R.regime)), sort(unique(R.I))
    color = Dict("GS" => SAMPLER_COLORS["GS"], "AG" => SAMPLER_COLORS["AG"])
    label = Dict("GS" => "GS", "AG" => "AG (γ = 1/√κ̂)")
    titles = Dict(1 => "Regime 1: ϖ = 0.1", 2 => "Regime 2: ϖ = $(Int(REGIME2))/√I")
    guides = Dict("AG" => (0.5, :dash, L"\propto \hat{\kappa}^{1/2}"), "GS" => (1.0, :dot, L"\propto \hat{\kappa}"))
    # Median over the repetitions; with repetitions not converged at the deadline (Inf) it is
    # drawn only if it is finite (more than half have converged).
    function med(r, m, column)
        T = R[(R.regime .== r) .& (R.method .== m), :]
        isempty(T) && return DataFrame(; I = Int[], y = Float64[])
        g = sort(combine(groupby(T, :I), column => (v -> median(replace(v, NaN => Inf))) => :y), :I)
        return g[isfinite.(g.y), :]
    end
    function ticks(lo, hi)
        grid(ms) = filter(x -> lo / 1.05 <= x <= hi * 1.05,
                          [m * 10.0^k for k in floor(Int, log10(lo)):ceil(Int, log10(hi)) for m in ms])
        t = grid((1,))
        length(t) < 3 && (t = grid((1, 2, 5)))
        length(t) < 3 && (t = grid((1, 2, 3, 5)))
        all(x -> isinteger(log10(x)), t) && last(t) >= 10_000 &&
            return (t, [L"10^{%$(round(Int, log10(x)))}" for x in t])
        return (t, [x >= 1 ? string(round(Int, x)) : string(round(x; sigdigits = 1)) for x in t])
    end
    xt = [x for x in (100, 1000, 10_000, 100_000) if first(sizes) <= x <= last(sizes)]
    xticks = (xt, [L"10^{%$(round(Int, log10(x)))}" for x in xt])
    ROWS = ((:i_1_01, L"\hat{i}_{1.01} \mathrm{\ (sweeps)}", ("AG", "GS")),
            (:iact_worst, L"\mathrm{worst\ IACT\ (sweeps)}", ("AG",)))
    # One panel of the figure. `alone`: drawn by itself (title naming the experiment, label of
    # the abscissa, legend, the markers of the panel of the truncated Gaussians, and the range
    # of its own values instead of the range of the row).
    function panel(row, col; alone = false)
        column, ylabel, guided = ROWS[row]
        r = regimes[col]
        values = filter(isfinite, (alone ? R[R.regime .== r, :] : R)[!, column])
        lims = isempty(values) ? (1.0, 10.0) : (minimum(values) / 1.4, maximum(values) * 1.4)
        p = plot(; xscale = :log10, yscale = :log10, xticks, xlims = (first(sizes) / 1.25, last(sizes) * 1.25),
                 xlabel = alone || row == length(ROWS) ? L"G" : "", ylims = lims, yticks = ticks(lims...),
                 ylabel = alone || col == 1 ? ylabel : "",
                 title = alone ? "Matrix factorization, Regime $r" : row == 1 ? titles[r] : "", framestyle = :box,
                 grid = true, gridalpha = 0.15, legend = alone || (row == 1 && col == 1) ? :topleft : false)
        for m in ("GS", "AG")
            g = R[(R.regime .== r) .& (R.method .== m), :]
            for h in groupby(g, :repetition)            # one faint line per repetition
                h = sort(h[isfinite.(h[!, column]), :], :I)
                isempty(h) || plot!(p, h.I, h[!, column]; color = color[m], linewidth = 1, linealpha = 0.3, label = "")
            end
            t = med(r, m, column)
            isempty(t) || plot!(p, t.I, t.y; color = color[m], linewidth = 2.4,
                                marker = alone && m == "GS" ? :utriangle : :circle, markersize = alone ? 4.5 : 3.5,
                                markerstrokewidth = 0, label = label[m])
        end
        κ = sort(K[(K.regime .== r) .& in.(K.I, Ref(sizes)), :], :I)
        for m in ("AG", "GS")
            m in guided || continue
            e, style, text = guides[m]
            t = med(r, m, column)
            t = t[in.(t.I, Ref(κ.I)), :]
            isempty(t) && continue
            anchor = t.y[end] / only(κ.iact_gibbs[κ.I .== t.I[end]])^e
            plot!(p, κ.I, anchor .* κ.iact_gibbs .^ e; color = GUIDE_COLOR, linestyle = style, linewidth = 1.6,
                  label = text)
        end
        return p
    end
    panels = [panel(row, col) for row in eachindex(ROWS) for col in eachindex(regimes)]
    figure = plot(panels...; layout = (length(ROWS), length(regimes)), size = (500 * length(regimes), 290 * length(ROWS)),
                  titlefontsize = 12, guidefontsize = 11, tickfontsize = 9, legendfontsize = 8,
                  left_margin = 7Plots.mm, bottom_margin = 5Plots.mm, background_color = :white)
    save_figure(figure, joinpath(OUT, "mf_sim_iact"))
    # The top left panel alone: the right half of the figure of the main text.
    highlight = plot(panel(1, 1; alone = true); size = (500, 320), titlefontsize = 12, guidefontsize = 11,
                     tickfontsize = 9, legendfontsize = 8, left_margin = 4Plots.mm, bottom_margin = 3Plots.mm,
                     background_color = :white)
    save_figure(highlight, joinpath(OUT, "sim_highlight_mf"))

    slope(x, y) = length(x) >= 2 ? loglog_slope(x, y) : NaN
    open(joinpath(OUT, "summary.txt"), "w") do file
        out(args...) = (println(args...); println(file, args...))
        out("$(maximum(R.repetition) + 1) repetitions of $(CHAINS) chains; N = max($(FACTOR) × largest î_1.01, $(N_MIN)) per target; ",
            "IACT from the last 2N/3 (OBM, batch = kept/$(BATCHES)); median [min, max] over the repetitions")
        T = unique(R[R.regime .== R.run_regime, [:regime, :I, :method, :sweeps, :seconds, :complete]])
        out(@sprintf("total: %.3g sweeps (all chains), %.1f min", CHAINS * (maximum(R.repetition) + 1) * sum(T.sweeps),
                     sum(T.seconds) / 60))
        cut = T[.!T.complete, :]
        isempty(cut) || out("CUT BY THE DEADLINE (convergence times found so far, no IACT): ",
                            join(["R$(x.regime) I = $(x.I) $(x.method) ($(x.sweeps) sweeps)" for x in eachrow(cut)], ", "))
        for r in regimes
            out("\n", titles[r])
            for I in sizes
                line = @sprintf("  I = %5d:", I)
                stats = Dict{String,Any}()
                for m in ("GS", "AG")
                    g = R[(R.regime .== r) .& (R.I .== I) .& (R.method .== m), :]
                    isempty(g) && continue
                    stats[m] = (; i = median(g.i_1_01), iact = median(g.iact_worst))
                    line *= @sprintf("  %s î %7.0f [%7.0f, %7.0f] sd log10 %.2f, N %7d, IACT %7.4g [%7.4g, %7.4g] (%s), batch/IACT %3.0f |",
                                     m, median(g.i_1_01), minimum(g.i_1_01), maximum(g.i_1_01), std(log10.(g.i_1_01)), g.sweeps[1],
                                     median(g.iact_worst), minimum(g.iact_worst), maximum(g.iact_worst),
                                     g.worst_function[1], g.batch[1] / median(g.iact_worst))
                end
                haskey(stats, "GS") && haskey(stats, "AG") &&
                    (line *= @sprintf("  GS/AG: î %5.1f, IACT %5.1f", stats["GS"].i / stats["AG"].i, stats["GS"].iact / stats["AG"].iact))
                out(line)
            end
            for m in ("GS", "AG")
                a, b = med(r, m, :i_1_01), med(r, m, :iact_worst)
                known(t) = t[[any((K.regime .== r) .& (K.I .== I)) for I in t.I], :]
                κ(t) = [only(K.iact_gibbs[(K.regime .== r) .& (K.I .== I)]) for I in t.I]
                out(@sprintf("  %s slopes of the medians: î_1.01 against I %.2f, against κ̂ %.2f; worst IACT against I %.2f, against κ̂ %.2f",
                             m, slope(a.I, a.y), slope(κ(known(a)), known(a).y), slope(b.I, b.y), slope(κ(known(b)), known(b).y)))
            end
            kr = sort(K[K.regime .== r, :], :I)
            out("  κ̂: ", join(["I = $(x.I): $(round(x.iact_gibbs; sigdigits = 4)) ($(x.source))" for x in eachrow(kr)], ", "))
        end
    end
end

if MODE != "none"                       # "none": the file is included for its functions (tests)
    MODE == "run" && run_repeated()
    plot_repeated()
end
