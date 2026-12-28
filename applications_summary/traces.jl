# Trace figure of the applications: one chain of GS and of AG (h = π) in each of the three
# applications with real data, for its slowest monitored quantity, from iteration 0.
#
#   crossed effects   a⁽⁰⁾         start out of stationarity (effects ~ N(0, 1)), γ = 0.01, 10⁴ sweeps, chain 2
#   probit            intercept    start out of stationarity (intercept at 3),    γ = 0.01, 10⁴ sweeps, chain 3
#   MovieLens         μ            the start of the tables,                       γ = 0.1,  10³ sweeps, chain 1
#
# The chains are short runs of the three run.jl scripts, written to results/traces/<application>
# (chain c of a sampler has the same seed whatever the number of chains and of sweeps).
#
#   julia -t 8 applications_summary/traces.jl          # runs the chains not yet on disk, then draws
#   julia applications_summary/traces.jl plot          # draws from the chains on disk
#
# The crossed chains take under a minute, the probit chains about 5 minutes, and the
# MovieLens chains (whole data) about 25 minutes. Writes results/traces/applications_traces.{pdf,png}.

include(joinpath(@__DIR__, "..", "utils", "setup.jl"))
using LaTeXStrings, Plots
include(joinpath(ROOT, "utils", "plotting.jl"))

const OUT = mkpath(abspath(option("output", joinpath(RESULTS_ROOT, "traces"))))
const TRACES = (
    crossed = (folder = "crossed_effects", options = ["--start=far", "--sweeps=10000"], gamma = "0.01", chain = 2,
               quantity = "a0", ylabel = L"a^{(0)}", title = "Crossed random effects (InstEval)"),
    probit = (folder = "probit", options = ["--start=far", "--sweeps=10000", "--thin-gs=1", "--precision=double"],
              gamma = "0.01", chain = 3, quantity = "(Intercept)", ylabel = "intercept",
              title = "Probit regression (voter data)"),
    movielens = (folder = "matrix_factorization_movielens", options = ["--sweeps=1000"], gamma = "0.1", chain = 1,
                 quantity = "mu", ylabel = L"\mu", title = "Matrix factorization (MovieLens)"),
)

chain_file(app, method) = joinpath(OUT, String(app), "raw", method * "_chain" * lpad(TRACES[app].chain, 2, '0') * ".bin")

"""Runs the chains 1, …, `chain` of GS and AG of an application, unless the one of the figure is on disk."""
function run_chains(app)
    T = TRACES[app]
    all(isfile, (chain_file(app, "GS"), chain_file(app, "AG-" * T.gamma))) && return
    run(`$(Base.julia_cmd()) -t $(Threads.nthreads()) $(joinpath(ROOT, T.folder, "run.jl")) --stage=chains
         --samplers=GS,AG --gammas=$(T.gamma) --chains=$(T.chain) --output=$(joinpath(OUT, String(app))) $(T.options)`)
end

"""The quantity of the figure along a chain: iterations 0, 1, …"""
function trace(app, method)
    file = chain_file(app, method)
    isfile(file) || error("$file not found: run this script without `plot`")
    names = readlines(joinpath(OUT, String(app), "raw", "names.txt"))
    j = findfirst(==(TRACES[app].quantity), names)
    y = open(file) do io
        n, k = read(io, Int64), read(io, Int64)
        T = filesize(file) - 16 == 8 * n * k ? Float64 : Float32
        Float64.(read!(io, Matrix{T}(undef, n, k))[:, j])
    end
    all(isfinite, y) || error("$file: the trace is not finite")
    return 0:(length(y) - 1), y
end

function panel(app)
    T = TRACES[app]
    series = ["GS" => trace(app, "GS"), "AG" => trace(app, "AG-" * T.gamma)]
    lo = minimum(minimum(last(s)[2]) for s in series)
    hi = maximum(maximum(last(s)[2]) for s in series)
    span = max(hi - lo, eps())
    p = plot(; title = T.title, ylabel = T.ylabel, xlabel = "iteration", framestyle = :box,
             grid = true, gridalpha = 0.15, legend = :top, legend_columns = length(series),
             ylims = (lo - 0.04span, hi + 0.2span),
             xformatter = x -> string(round(Int, x)))          # 20000, not 2.00×10⁴
    for (m, (x, y)) in series
        color = SAMPLER_COLORS[m]
        plot!(p, x, y; color, linealpha = SAMPLER_ALPHA, linewidth = 1.3, label = "")
        plot!(p, [NaN], [NaN]; color, linealpha = SAMPLER_ALPHA, linewidth = 2,
              label = m == "GS" ? "GS" : "AG (γ = $(T.gamma))")
    end
    return p
end

if !("plot" in ARGS)
    foreach(run_chains, keys(TRACES))
end
panels = map(panel, collect(keys(TRACES)))
n = length(panels)
figure = plot(panels...; layout = (1, n), size = (500n, 430), titlefontsize = 12,
              guidefontsize = 11, tickfontsize = 9, legendfontsize = 9,
              left_margin = 8Plots.mm, bottom_margin = 8Plots.mm, top_margin = 2Plots.mm,
              background_color = :white)
save_figure(figure, joinpath(OUT, "applications_traces"))
