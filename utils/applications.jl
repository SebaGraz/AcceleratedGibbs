# Shared driver of the three applications with real data: crossed_effects/run.jl,
# probit/run.jl and matrix_factorization_movielens/run.jl include this file, give the
# settings of the paper and the model, and call `run_application`.
#
# Protocol
# --------
#   - Samplers: GS; AG with step size h = π and friction γ ∈ {0.1, 0.01, 0.001} (one sampler
#     per γ, named AG-0.1, …); NUTS (utils/nuts.jl: AdvancedHMC, diagonal metric, Stan's
#     warm-up of 1000 transitions, target acceptance 0.8, maximum depth 10).
#   - 5 chains per sampler. Chain c of every sampler starts at the same initial state.
#   - One iteration is one sweep of GS or AG, and one gradient evaluation of NUTS. A chain
#     has N iterations (N can differ between the samplers of an application); the NUTS
#     warm-up is not counted in N, and its transitions are not kept.
#   - Burn-in: the first N/3 iterations of each chain.
#   - Convergence time î_{1.01}: the first n on a geometric grid (ratio 1.02, from 100) at
#     which R̂(n) < 1.01 for every monitored quantity, R̂(n) being the rank-normalised split
#     R̂ of the draws with iteration in (n/2, n] of the chains of the sampler. A sampler has
#     converged if î_{1.01} ≤ N/3; otherwise its ESS are not computed (NaN).
#   - ESS of every monitored quantity from the kept draws, per 10³ iterations (see "ESS"
#     below).
#   - Time: seconds per 10³ iterations on one core, measured apart (stage `cost`) from the
#     end state of a chain. The times of the tables are iterations × this cost.
#
# Stages (--stage=all, or a comma-separated subset; they run in this order)
# ------------------------------------------------------------------------
#   chains    GS and AG: one task per chain, on the threads of Julia (`julia -t`).
#   nuts      NUTS: one task per chain.
#   cost      seconds per 10³ iterations of GS, AG (the cost of a sweep of AG does not
#             depend on γ) and NUTS, one after the other on one core.
#   summary   R̂, î and ESS from the files of the chains (no data, no sampler needed).
# A chain already on disk is not run again: an interrupted run can be relaunched with the
# same command, and samplers can be run one at a time (--samplers, --gammas).
#
# Options (defaults: the settings of the paper, given by each run.jl)
# --------------------------------------------------------------------
#   --stage=chains,nuts,cost,summary   --samplers=GS,AG,NUTS   --gammas=0.1,0.01,0.001
#   --h=pi                    step size of AG (pi, pi/2 or a number)
#   --chains=5
#   --sweeps=N                iterations per chain of every sampler, or per sampler:
#   --sweeps-gs=N  --sweeps-ag=N  --sweeps-nuts=N
#   --thin-gs=k               GS chains are stored every k sweeps (AG chains are always
#                             stored at every sweep: with h = π consecutive sweeps are
#                             negatively correlated and thinning would change the ESS)
#   --precision=single|double precision in which the GS and AG chains are stored
#   --start=cold|far          initial state (far: the start out of stationarity of the
#                             trace figure, where the model has one)
#   --nuts-warmup=1000        warm-up transitions of NUTS
#   --seed=1  --output=<folder>  --progress=60 (seconds between progress reports; 0: none)
#   --overwrite               run again the chains already on disk
#
# Files, in results/<application> (or --output)
# ---------------------------------------------
#   problem.csv               size of the problem
#   raw/names.txt             monitored quantities
#   raw/<sampler>_chainNN.bin the chain: monitored quantities, one row per stored iteration
#                             (GS, AG: row 1 is the initial state; NUTS: one row per
#                             transition), as raw little-endian binary: two Int64 (rows,
#                             columns), then the entries column by column (Float64, or
#                             Float32 with --precision=single)
#   raw/<sampler>_chainNN.csv its settings, seed and wall-clock time
#   raw/NUTS_chainNN_transitions.csv   per transition: gradient evaluations, depth, …
#   state/                    end states of the first chains, for the stage `cost`
#   cost.csv                  seconds per 10³ iterations
#   convergence.csv           per sampler: î_{1.01}, î_{1.05}, N, burn-in, converged
#   ess.csv                   per sampler and quantity: ESS per 10³ iterations, R̂ of the
#                             kept draws, mean, sd
#   nuts_chains.csv           per NUTS chain: warm-up, step size, tree sizes
#
# ESS
# ---
# Overlapping batch means of the rank-normalised kept draws (`batch_means_ess` with
# `ranked = true` in utils/diagnostics.jl: batch length n^{2/3}, no reversibility assumed,
# no cap; the normal scores make it invariant under monotone transformations, so that it is
# the same for a precision and its standard deviation, and stable for heavy-tailed
# quantities). `ess_per_1000` in ess.csv is, for probit and MovieLens, the ESS of the
# pooled chains divided by their kept iterations; for the crossed model the mean over the
# chains of the single-chain ESS divided by the kept iterations of a chain (as in Table 1
# of arXiv:1803.09460). `ess_per_1000_raw` is the same from the draws as they are (not
# rank-normalised): it agrees with `ess_per_1000` for the quantities with light tails.

include(joinpath(@__DIR__, "setup.jl"))
using CSV, DataFrames, LinearAlgebra, Mmap, Printf, Random, Serialization, Statistics
using AcceleratedGibbs: GS, AG
include(joinpath(@__DIR__, "diagnostics.jl"))
include(joinpath(@__DIR__, "nuts.jl"))
const NB = NUTSBaseline
BLAS.set_num_threads(1)

const STAGE_ORDER = ["chains", "nuts", "cost", "summary"]
const FLAGS = ["stage", "samplers", "gammas", "h", "chains", "sweeps", "sweeps-gs", "sweeps-ag",
               "sweeps-nuts", "thin-gs", "precision", "start", "nuts-warmup", "seed", "output",
               "progress", "overwrite"]
const PROGRESS_EVERY = parse(Float64, option("progress", "60"))    # seconds; 0: no report
const MIN_DRAWS = 8                                         # below: ESS and R̂ are NaN
const RHAT_THRESHOLDS = [1.01, 1.05]                        # î_{1.01} (the paper), î_{1.05}

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

"""An integer given as `1000000` or `1e6`."""
function to_int(s)
    x = parse(Float64, s)
    isinteger(x) || error("$s is not an integer")
    return Int(x)
end
to_step(s) = s == "pi" ? Float64(π) : s == "pi/2" ? π / 2 : parse(Float64, s)

"""
    settings(; app, id, sweeps, thin_gs = 1, precision = "double", starts = ("cold",),
             ess = "pooled", extra_flags = String[])

Settings of a run: the defaults of an application (`sweeps = (GS = …, AG = …, NUTS = …)`
iterations per chain, `thin_gs`, `precision`, the initial states it has, its convention
for the ESS, `id` for the seeds) with the options of the command line.
"""
function settings(; app::Symbol, id::Int, sweeps::NamedTuple, thin_gs::Int = 1,
                  precision::String = "double", starts = ("cold",), ess::String = "pooled",
                  extra_flags = String[])
    known = vcat(FLAGS, extra_flags)
    for a in ARGS
        name = startswith(a, "--") ? String(split(a[3:end], "=")[1]) : ""
        name in known || error("unknown argument $a (options: ", join("--" .* known, ", "), ")")
    end
    every = option("sweeps", "")
    N(key, default) = to_int(option("sweeps-" * key, every == "" ? string(default) : every))
    stage = option("stage", "all")
    stages = stage == "all" ? STAGE_ORDER : String.(split(stage, ","))
    all(in(STAGE_ORDER), stages) || error("--stage must be all or among ", join(STAGE_ORDER, ", "))
    samplers = String.(split(option("samplers", "GS,AG,NUTS"), ","))
    all(in(("GS", "AG", "NUTS")), samplers) || error("--samplers must be among GS, AG, NUTS")
    precision = option("precision", precision)
    precision in ("single", "double") || error("--precision must be single or double")
    start = option("start", "cold")
    start in starts || error("--start must be among ", join(starts, ", "), " for $app")
    return (; app, id, ess, stages = filter(in(stages), STAGE_ORDER), samplers,
            gammas = String.(split(option("gammas", "0.1,0.01,0.001"), ",")),
            h = to_step(option("h", "pi")), chains = parse(Int, option("chains", "5")),
            sweeps = (GS = N("gs", sweeps.GS), AG = N("ag", sweeps.AG), NUTS = N("nuts", sweeps.NUTS)),
            thin_gs = parse(Int, option("thin-gs", string(thin_gs))), precision,
            draw_type = precision == "single" ? Float32 : Float64, start,
            warmup = parse(Int, option("nuts-warmup", "1000")), seed = parse(Int, option("seed", "1")),
            overwrite = option("overwrite", "false") == "true",
            out = abspath(option("output", joinpath(RESULTS_ROOT, String(app)))))
end

wanted(R, method) = (startswith(method, "AG") ? "AG" : method) in R.samplers
gamma_of(method) = startswith(method, "AG-") ? parse(Float64, method[4:end]) : NaN
sweeps_of(R, method) = R.sweeps[Symbol(startswith(method, "AG") ? "AG" : method)]
thin_of(R, method) = method == "GS" ? R.thin_gs : 1
burn_of(N) = N ÷ 3
sampler(R, method) = method == "GS" ? GS() : AG(R.h, gamma_of(method))

# Seeds: one stream for the initial state of chain c (shared by the samplers) and one per
# (sampler, chain).
method_id(m) = m == "init" ? 0 : m == "GS" ? 1 : m == "NUTS" ? 2 :
               10_000 + round(Int, -1000 * log10(gamma_of(m)))
chain_seed(R, m, c) = R.seed * 10^9 + R.id * 10^8 + method_id(m) * 10^3 + c
init_rng(R, c) = Xoshiro(chain_seed(R, "init", c))

# ---------------------------------------------------------------------------
# Messages and progress meter. Every chain counts its iterations in a `Meter`, and every
# --progress seconds one report of all the chains of the stage is printed, with a line per
# sampler and a cell per chain:
#
#   [progress | probit, GS and AG | 03 Dec 14:05:10, 1.2 h after the start | chains: 20 running, 0 queued, 0 saved]
#       AG-0.1      12.4%   12.3%   12.4%   12.5%   12.4%   44.1 sweeps/s, about 8.3 h left
#
# A cell is the part done of the iterations of the chain; for NUTS, of the warm-up
# transitions (`warm-up 41.2%`) and then of its gradient evaluations; `queued` while the
# chain waits for a thread, `saved` once its file is written. Rate and time left are those
# of the chain of the line that is furthest from the end. The report is printed by the
# chain that first notices that it is due, so it needs no free thread.
# ---------------------------------------------------------------------------

const PRINT_LOCK = ReentrantLock()
function say(args...)
    @lock PRINT_LOCK begin
        println(args...)
        flush(stdout)
    end
end

struct Phase
    name::Symbol                        # :queued, :warmup, :running or :saved
    total::Int                          # iterations of the phase
    unit::String
    started::Float64                    # time() at its start
end
mutable struct Meter
    const row::String                   # line of the report: the sampler
    const chain::Int
    @atomic phase::Phase
    @atomic done::Int                   # iterations of the phase done so far
end
const METERS = Meter[]                                      # the chains of the current stage
const METER_LOCK = ReentrantLock()
const NEXT_REPORT = Threads.Atomic{Float64}(Inf)            # time() of the next report
const STAGE = Ref(("", 0.0))                                # what runs, and since when

"""Start of a stage: its chains replace those of the previous one in the reports."""
function progress_stage!(title)
    @lock METER_LOCK empty!(METERS)
    STAGE[] = (String(title), time())
    NEXT_REPORT[] = PROGRESS_EVERY > 0 ? time() + PROGRESS_EVERY : Inf
    return nothing
end

"""Meter of a chain that waits to be run (`queued` in the reports)."""
function Meter(row::AbstractString, chain::Int)
    m = Meter(String(row), chain, Phase(:queued, 0, "", time()), 0)
    @lock METER_LOCK push!(METERS, m)
    return m
end

"""The chain enters a phase (`:warmup` or `:running`) of `total` iterations."""
function start!(m::Meter, name::Symbol, total::Int, unit::String)
    @atomic m.done = 0
    @atomic m.phase = Phase(name, total, unit, time())
    return m
end
"""The chain is finished and written to disk."""
saved!(m::Meter) = (@atomic m.phase = Phase(:saved, 0, "", time()); m)

"""`done` iterations of the current phase are done; prints the report of the stage if it is due."""
@inline function tick!(m::Meter, done::Int)
    @atomic m.done = done
    PROGRESS_EVERY > 0 && time() >= NEXT_REPORT[] && progress_report()
    return nothing
end

duration_str(s) = s < 90 ? @sprintf("%.0f s", s) : s < 5400 ? @sprintf("%.0f min", s / 60) :
                  s < 172_800 ? @sprintf("%.1f h", s / 3600) : @sprintf("%.1f days", s / 86_400)
rate_str(r, unit) = r >= 1 ? @sprintf("%.3g %s/s", r, unit) :
                    60r >= 1 ? @sprintf("%.3g %s/min", 60r, unit) : @sprintf("%.3g %s/h", 3600r, unit)

function progress_cell(p::Phase, done::Int)
    p.name === :queued && return "queued"
    p.name === :saved && return "saved"
    part = @sprintf("%.1f%%", 100 * min(done, p.total) / max(p.total, 1))
    return p.name === :warmup ? "warm-up " * part : part
end

function progress_report()
    now, due = time(), NEXT_REPORT[]
    # Only the chain that moves the time of the next report prints this one.
    now >= due && Threads.atomic_cas!(NEXT_REPORT, due, now + PROGRESS_EVERY) === due || return
    chains = [(; m.row, m.chain, phase = (@atomic m.phase), done = (@atomic m.done))
              for m in @lock METER_LOCK copy(METERS)]
    isempty(chains) && return
    count(name) = Base.count(c -> c.phase.name === name, chains)
    lines = map(unique(c.row for c in chains)) do row
        mine = sort(filter(c -> c.row == row, chains); by = c -> c.chain)
        all(c -> c.phase.name === :saved, mine) && return nothing
        active = [c for c in mine if c.phase.name in (:warmup, :running) && c.done > 0]
        warm = filter(c -> c.phase.name === :warmup, active)
        pool = isempty(warm) ? active : warm
        ending = ""
        if !isempty(pool)
            left(c) = (c.phase.total - min(c.done, c.phase.total)) * (now - c.phase.started) / c.done
            c = pool[argmax(left.(pool))]
            ending = "   " * rate_str(c.done / max(now - c.phase.started, 1e-9), c.phase.unit) *
                     ", about " * duration_str(left(c)) * " left" * (isempty(warm) ? "" : " in the warm-up")
        end
        (; row, cells = [progress_cell(c.phase, c.done) for c in mine], ending)
    end
    lines = filter(!isnothing, lines)
    isempty(lines) && return
    name_width = maximum(textwidth(l.row) for l in lines)
    cell_width = maximum(textwidth(c) for l in lines for c in l.cells)
    title, t0 = STAGE[]
    say("[progress | ", title, " | ", Libc.strftime("%d %b %H:%M:%S", now), ", ",
        duration_str(now - t0), " after the start | chains: ", count(:warmup) + count(:running),
        " running, ", count(:queued), " queued, ", count(:saved), " saved]\n",
        join(["    " * rpad(l.row, name_width) * " " * join(lpad.(l.cells, cell_width + 2)) * l.ending
              for l in lines], "\n"))
    return nothing
end

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

function write_atomic(f, path)
    tmp = path * ".tmp"
    f(tmp)
    mv(tmp, path; force = true)
end
write_matrix(path, A::Matrix{<:Union{Float32,Float64}}) = write_atomic(path) do tmp
    open(io -> (write(io, Int64(size(A, 1)), Int64(size(A, 2))); write(io, A)), tmp, "w")
end
"""Entry type of the `n × k` matrix stored at `path`, from the size of the file."""
function entry_type(path, n, k)
    bytes = filesize(path) - 16
    bytes == 8 * n * k && return Float64
    bytes == 4 * n * k && return Float32
    error("$path: $bytes bytes after the header do not hold $n × $k Float64 or Float32 entries")
end
function read_matrix(path)
    open(path) do io
        n, k = read(io, Int64), read(io, Int64)
        return read!(io, Matrix{entry_type(path, n, k)}(undef, n, k))
    end
end
write_csv(path, table) = write_atomic(tmp -> CSV.write(tmp, table), path)

# A matrix of draws above `MMAP_ABOVE` bytes (probit: 796 quantities, 3.2 GB per chain of
# 10⁶ sweeps in single precision) is not held in memory: the chain writes it through a
# memory map of its file, in the same format, and the summary reads it through one.
const MMAP_ABOVE = parse(Int, get(ENV, "AG_MMAP_ABOVE", string(2^30)))

"""
Matrix of `n × k` draws of the chain saved at `path`, and its file handle: an array in
memory (handle `nothing`) or, above `MMAP_ABOVE` bytes, a memory map of `path * ".tmp"`.
"""
function draws_matrix(path, n::Int, k::Int, T::Type)
    sizeof(T) * n * k <= MMAP_ABOVE && return Matrix{T}(undef, n, k), nothing
    io = open(path * ".tmp", "w+")
    write(io, Int64(n), Int64(k))
    return Mmap.mmap(io, Matrix{T}, (n, k), 16), io
end
"""Writes the draws of `draws_matrix` to `path` (in both cases the file appears when complete)."""
function save_draws(path, draws::Matrix, io)
    io === nothing && return write_matrix(path, draws)
    Mmap.sync!(draws)
    close(io)
    mv(path * ".tmp", path; force = true)
end
"""`read_matrix`, through a memory map above `MMAP_ABOVE` bytes (read-only)."""
function map_matrix(path)
    filesize(path) <= MMAP_ABOVE + 16 && return read_matrix(path)
    open(path) do io
        n, k = read(io, Int64), read(io, Int64)
        return Mmap.mmap(io, Matrix{entry_type(path, n, k)}, (n, k), 16)
    end
end

chain_base(dir, method, c) = joinpath(dir, "raw", @sprintf("%s_chain%02d", method, c))

"""
A chain is done when its one-row summary exists; it is written last. A folder never
mixes chains of a sampler with different lengths, initial states, storage or step size.
"""
function done(R, base, method)
    isfile(base * ".csv") || return false
    R.overwrite && return false
    meta = CSV.read(base * ".csv", DataFrame)
    differs(what, old, new) = error("$base.csv holds a chain with $what = $old, not $new: use another --output, or --overwrite")
    only(meta.sweeps) == sweeps_of(R, method) || differs("N", only(meta.sweeps), sweeps_of(R, method))
    String(only(meta.start)) == R.start || differs("--start", only(meta.start), R.start)
    method == "NUTS" && return true
    only(meta.thin) == thin_of(R, method) || differs("thin", only(meta.thin), thin_of(R, method))
    method == "GS" || only(meta.h) ≈ R.h || differs("--h", only(meta.h), R.h)
    return true
end

# ---------------------------------------------------------------------------
# Stage `chains`: GS and AG
# ---------------------------------------------------------------------------

"""
`draws[t ÷ thin + 1, :]`: monitored quantities after sweep t, for the multiples t of `thin`
(row 1: the initial state). The sweeps done are counted in `meter`.
"""
function run_chain!(st, A, S, N::Int, rng, meter::Meter, draws::Matrix; thin::Int = 1)
    draws[1, :] .= A.monitor(st)
    start!(meter, :running, N, "sweeps")
    t0 = time()
    for t in 1:N
        A.sweep!(st, S, rng)
        t % A.refresh_every == 0 && A.refresh!(st)
        t % thin == 0 && (draws[t ÷ thin + 1, :] .= A.monitor(st))
        tick!(meter, t)
    end
    return time() - t0
end

function stage_chains(R, A, dir)
    methods = filter(m -> wanted(R, m), vcat("GS", "AG-" .* R.gammas))
    for m in methods
        sweeps_of(R, m) % thin_of(R, m) == 0 ||
            error("--thin-gs=$(thin_of(R, m)) does not divide the $(sweeps_of(R, m)) sweeps of $m")
    end
    # The end states of chain 1 of GS and of the first AG are kept for the stage `cost`.
    keep_state = Dict("GS" => "GS", "AG-" * first(R.gammas) => "AG")
    jobs = [(m, c) for m in reverse(methods) for c in 1:R.chains if !done(R, chain_base(dir, m, c), m)]
    rows(m) = sweeps_of(R, m) ÷ thin_of(R, m) + 1
    say("[$(R.app)] chains: $(length(jobs)) to run (", join(["$m: N = $(sweeps_of(R, m))" *
        (thin_of(R, m) == 1 ? "" : ", stored every $(thin_of(R, m)) sweeps") for m in methods], "; "), ")",
        R.precision == "single" ? ", stored in single precision" : "")
    # Room on the disk, checked before any chain starts: a chain written through a memory
    # map that runs out of disk kills the whole process.
    need = sum((16 + sizeof(R.draw_type) * rows(m) * length(A.names) for (m, _) in jobs); init = 0)
    free = diskstat(dir).available
    say(@sprintf("[%s] disk: these chains take %.1f GB, %.1f GB are free in %s", R.app, need / 1e9, free / 1e9, dir))
    need <= free ||
        error(@sprintf("not enough room for the %d chains: %.1f GB needed, %.1f GB free in %s. Free some space, or run fewer samplers at a time (--samplers, --gammas)",
                       length(jobs), need / 1e9, free / 1e9, dir))
    progress_stage!("$(R.app), GS and AG")
    meters = Dict(job => Meter(job...) for job in sort(jobs; by = j -> (findfirst(==(j[1]), methods), j[2])))
    @sync for (m, c) in jobs
        Threads.@spawn begin
            base, N, thin = chain_base(dir, m, c), sweeps_of(R, m), thin_of(R, m)
            seed = chain_seed(R, m, c)
            rng = Xoshiro(seed)
            st = A.init(c)
            draws, io = draws_matrix(base * ".bin", rows(m), length(A.names), R.draw_type)
            seconds = run_chain!(st, A, sampler(R, m), N, rng, meters[(m, c)], draws; thin)
            save_draws(base * ".bin", draws, io)
            c == 1 && haskey(keep_state, m) &&
                serialize(joinpath(dir, "state", keep_state[m] * ".jls"), (; method = m, st))
            write_csv(base * ".csv",
                      DataFrame(; app = String(R.app), method = m, gamma = gamma_of(m),
                                h = m == "GS" ? NaN : R.h, chain = c, sweeps = N, burn = burn_of(N),
                                start = R.start, seconds, seed, threads = Threads.nthreads(), thin,
                                precision = R.precision))
            saved!(meters[(m, c)])
            say("[$(R.app) $m $c] saved: $N sweeps in ", duration_str(seconds))
        end
    end
end

# ---------------------------------------------------------------------------
# Stage `nuts`
# ---------------------------------------------------------------------------

transitions_table(phase, stats, gradients) =
    DataFrame(phase = fill(phase, length(stats)), transition = collect(1:length(stats)),
              gradients = gradients,                  # cumulative within the phase
              n_steps = Int[s.n_steps for s in stats],
              tree_depth = Int[s.tree_depth for s in stats],
              step_size = Float64[s.step_size for s in stats],
              acceptance_rate = Float64[s.acceptance_rate for s in stats],
              divergent = Bool[s.numerical_error for s in stats])

function stage_nuts(R, A, dir)
    wanted(R, "NUTS") || return say("[$(R.app)] NUTS is not among --samplers: not run")
    N, warmup = sweeps_of(R, "NUTS"), R.warmup
    jobs = [c for c in 1:R.chains if !done(R, chain_base(dir, "NUTS", c), "NUTS")]
    say("[$(R.app)] NUTS: $(length(jobs)) chains to run, N = $N gradient evaluations after a warm-up of $warmup transitions")
    progress_stage!("$(R.app), NUTS: warm-up of $warmup transitions, then $N gradient evaluations")
    meters = Dict(c => Meter("NUTS", c) for c in jobs)
    @sync for c in jobs
        Threads.@spawn begin
            base, meter = chain_base(dir, "NUTS", c), meters[c]
            T = A.nuts_target()
            seed = chain_seed(R, "NUTS", c)
            rng = Xoshiro(seed)
            x0, minv0 = A.nuts_start(A.init(c))
            t0 = time()
            start!(meter, :warmup, warmup, "transitions")
            h, κ, z, wgrads, wstats = NB.warmup(T, x0, minv0, warmup, rng; callback = (i, _) -> tick!(meter, i))
            wseconds = time() - t0
            a = NB.adapted(h, κ)
            say(@sprintf("[%s NUTS %d] warm-up: %d transitions, %d gradients, %.0f s, ε = %.3g",
                         R.app, c, length(wstats), wgrads, wseconds, a.ε))
            start!(meter, :running, N, "gradients")
            draws, grads, stats, seconds, z = NB.run(T, h, κ, z, N, A.nuts_monitor, rng;
                                                     callback = (_, g) -> tick!(meter, g))
            steps = Int[s.n_steps for s in stats]
            write_matrix(base * ".bin", draws)
            write_csv(base * "_transitions.csv",
                      vcat(transitions_table("warmup", wstats, cumsum(Int[s.n_steps for s in wstats])),
                           transitions_table("sampling", stats, grads)))
            c == 1 && serialize(joinpath(dir, "state", "NUTS.jls"), (; a.minv, a.ε, x = copy(z.θ)))
            none = isempty(stats)
            write_csv(base * ".csv",
                      DataFrame(; app = String(R.app), method = "NUTS", chain = c, sweeps = N,
                                burn = burn_of(N), start = R.start, warmup_scheduled = warmup,
                                warmup_transitions = length(wstats), warmup_gradients = wgrads,
                                warmup_seconds = wseconds,
                                step_size = a.ε,              # fixed after the warm-up
                                transitions = length(stats), gradients = none ? 0 : last(grads),
                                n_steps_min = none ? missing : minimum(steps),
                                n_steps_max = none ? missing : maximum(steps),
                                n_steps_mean = none ? missing : mean(steps),
                                tree_depth_max = none ? missing : maximum(s.tree_depth for s in stats),
                                acceptance = none ? missing : mean(s.acceptance_rate for s in stats),
                                divergent = none ? 0 : sum(s.numerical_error for s in stats),
                                seconds, seed, threads = Threads.nthreads()))
            saved!(meter)
            say("[$(R.app) NUTS $c] saved: $(length(stats)) transitions in ", duration_str(seconds))
        end
    end
end

# ---------------------------------------------------------------------------
# Stage `cost`: seconds per 10³ iterations on one core, from the end state of the first
# chain (GS, AG) and with the step size and metric adapted by the first NUTS chain.
# ---------------------------------------------------------------------------

function time_sweeps!(st, A, S, rng, n)
    return @elapsed for _ in 1:n
        A.sweep!(st, S, rng)
    end
end

function stage_cost(R, A, dir)
    out = joinpath(dir, "cost.csv")
    old = isfile(out) ? CSV.read(out, DataFrame; types = Dict(:method => String)) : DataFrame()
    rows = NamedTuple[]
    # A sampler that is not timed now (not among --samplers, or without an end state)
    # keeps the timing already in cost.csv.
    function keep_old(label)
        k = isempty(old) ? nothing : findfirst(==(label), old.method)
        k === nothing || push!(rows, (; method = label, s_per_1000 = old.s_per_1000[k], threads = old.threads[k]))
        say("[$(R.app)] $label is not timed", k === nothing ? "" : ": the timing of cost.csv is kept")
    end
    for label in ("GS", "AG")
        file = joinpath(dir, "state", label * ".jls")
        wanted(R, label) && isfile(file) || (keep_old(label); continue)
        saved = deserialize(file)
        S, st, rng = sampler(R, saved.method), saved.st, Xoshiro(1)
        time_sweeps!(st, A, S, rng, max(A.cost_sweeps ÷ 10, 1))
        t = median([time_sweeps!(st, A, S, rng, A.cost_sweeps) for _ in 1:5]) / A.cost_sweeps
        push!(rows, (; method = label, s_per_1000 = 1000t, threads = Threads.nthreads()))
        say(@sprintf("[%s] %s: %.4g s per 10³ sweeps", R.app, label, 1000t))
    end
    file = joinpath(dir, "state", "NUTS.jls")
    if wanted(R, "NUTS") && isfile(file)
        a = deserialize(file)
        T, rng = A.nuts_target(), Xoshiro(1)
        h, κ, z = NB.rebuild(T, a.minv, a.ε, a.x, rng)
        NB.time_per_gradient(T, h, κ, z, max(A.cost_gradients ÷ 10, 1), rng)
        t = median([NB.time_per_gradient(T, h, κ, z, A.cost_gradients, rng) for _ in 1:5])
        push!(rows, (; method = "NUTS", s_per_1000 = 1000t, threads = Threads.nthreads()))
        say(@sprintf("[%s] NUTS: %.4g s per 10³ gradients", R.app, 1000t))
    else
        keep_old("NUTS")
    end
    write_csv(out, DataFrame(rows))
end

# ---------------------------------------------------------------------------
# Stage `summary` (see "Protocol" and "ESS" in the header). For NUTS the iterations are
# gradient evaluations: a transition is kept if it is completed after the first N/3
# gradient evaluations, and the iterations of its kept draws are the gradient evaluations
# spent on them. A GS chain stored every `thin` sweeps has row i at iteration (i - 1) thin.
# ---------------------------------------------------------------------------

function stage_summary(R, dir)
    raw = joinpath(dir, "raw")
    names = readlines(joinpath(raw, "names.txt"))
    files = readdir(raw)
    metas(pattern) = [CSV.read(joinpath(raw, f), DataFrame) for f in files if occursin(pattern, f)]
    table(v) = isempty(v) ? DataFrame() : reduce(vcat, v; cols = :union)
    sampler_meta = table(metas(r"^(GS|AG-.+)_chain\d+\.csv$"))
    nuts_meta = table(metas(r"^NUTS_chain\d+\.csv$"))
    isempty(sampler_meta) && isempty(nuts_meta) && error("no chains in $raw")
    # Every sampler with chains on disk: GS, AG by decreasing γ, NUTS.
    on_disk = isempty(sampler_meta) ? String[] : unique(String.(sampler_meta.method))
    ags = sort(filter(startswith("AG-"), on_disk); by = gamma_of, rev = true)
    methods = vcat(filter(==("GS"), on_disk), ags, isempty(nuts_meta) ? String[] : ["NUTS"])

    ess, convergence = DataFrame(), DataFrame()
    retained, kept_gradients = Int[], Int[]
    for m in methods
        say("[$(R.app)] summary of $m: reading its chains (R̂ and ESS follow; this can take a while)")
        step = NaN                                          # step size of AG
        if m == "NUTS"
            sort!(nuts_meta, :chain)
            N = only(unique(nuts_meta.sweeps))
            burn = burn_of(N)
            Xs, iters = Matrix{Float64}[], Float64[]
            full, times = Matrix{Float64}[], AbstractVector{Int}[]
            for c in nuts_meta.chain
                base = chain_base(dir, m, c)
                tr = CSV.read(base * "_transitions.csv", DataFrame)
                g = Int.(tr.gradients[tr.phase .== "sampling"])
                keep = findall(>(burn), g)
                push!(full, read_matrix(base * ".bin"))     # one row per transition
                push!(times, g)                             # gradients spent when it ends
                push!(Xs, full[end][keep, :])
                # gradients spent on the kept transitions
                push!(iters, isempty(keep) ? 0 : g[keep[end]] - (keep[1] > 1 ? g[keep[1] - 1] : 0))
                push!(retained, length(keep))
                push!(kept_gradients, Int(iters[end]))
            end
            L = minimum(size.(Xs, 1))
            # pooled bulk ESS: the chains cut to the shortest, and the gradients spent on these draws
            pooled_iters = sum(L == 0 ? 0 : g[k[L]] - (k[1] > 1 ? g[k[1] - 1] : 0)
                               for (g, k) in zip(times, (findall(>(burn), g) for g in times)))
        else
            rows = sort(sampler_meta[sampler_meta.method .== m, :], :chain)
            N = only(unique(rows.sweeps))
            burn = burn_of(N)
            m == "GS" || (step = only(unique(rows.h)))       # one step size per AG
            thin = Int(only(unique(rows.thin)))             # stored every `thin` sweeps
            full = [map_matrix(chain_base(dir, m, c) * ".bin") for c in rows.chain]
            all(D -> size(D, 1) == N ÷ thin + 1, full) ||
                error("$raw: a chain of $m does not have the $(N ÷ thin + 1) rows of $N sweeps stored every $thin")
            times = AbstractVector{Int}[0:thin:N for _ in full]    # row i is iteration (i - 1) thin
            # kept: the rows with iteration above the burn-in
            Xs = [view(D, (burn ÷ thin + 2):size(D, 1), :) for D in full]
            L = N ÷ thin - burn ÷ thin                      # kept draws of a chain
            iters = fill(Float64(L * thin), length(Xs))     # sweeps they span
            pooled_iters = L * thin * length(Xs)
        end
        # Convergence times, from the whole chains (initial state included): for every
        # quantity and threshold, the first n with R̂(n) below the threshold, Inf if none.
        F = map(n -> n === nothing ? Inf : Float64(n),
                first_rhat_below(full, times, RHAT_THRESHOLDS; grid = rhat_grid(N), min_draws = MIN_DRAWS))
        i_1_01, i_1_05 = maximum(view(F, :, 1)), maximum(view(F, :, 2))
        converged = i_1_01 <= burn
        push!(convergence, (; app = String(R.app), method = m, gamma = gamma_of(m), h = step,
                            i_1_01, i_1_05, slowest_quantity = names[argmax(view(F, :, 1))],
                            sweeps = N, burn, converged, chains = length(Xs)))
        out = Vector{Any}(undef, length(names))
        Threads.@threads :dynamic for j in eachindex(names)
            columns = [Float64.(view(X, :, j)) for X in Xs]     # (chains stored in single precision)
            Y = reduce(hcat, [x[1:L] for x in columns])
            all_draws = reduce(vcat, columns)
            ok = L >= MIN_DRAWS
            # ESS per 10³ iterations, from the rank-normalised draws or from the draws as they are
            per_1000(ranked) =
                !converged ? NaN :
                R.ess == "pooled" ? (ok ? 1000 * batch_means_ess([x[1:L] for x in columns]; ranked) / pooled_iters : NaN) :
                1000 * mean(length(x) >= MIN_DRAWS ? batch_means_ess([x]; ranked) : NaN for x in columns) / mean(iters)
            out[j] = (; app = String(R.app), method = m, gamma = gamma_of(m), h = step, name = names[j],
                      ess_per_1000 = per_1000(true), ess_per_1000_raw = per_1000(false), rhat = ok ? rhat(Y) : NaN,
                      i_1_01 = F[j, 1], mean = isempty(all_draws) ? NaN : mean(all_draws),
                      sd = length(all_draws) > 1 ? std(all_draws) : NaN, chains = length(Xs),
                      draws_per_chain = L, sweeps = N, burn, convention = R.ess)
        end
        append!(ess, DataFrame(out))
        mine = ess[ess.method .== m, :]
        say("[$(R.app)] summary of $m: N = $N, î_1.01 = ", isfinite(i_1_01) ? string(Int(i_1_01)) : "> $N",
            " (", names[argmax(view(F, :, 1))], "; burn-in $burn)",
            converged ? @sprintf(", smallest ESS per 10³ iterations %.3g", minimum(mine.ess_per_1000)) :
                        ": NOT CONVERGED within the burn-in, no ESS",
            ", largest R̂ after the burn-in ", @sprintf("%.3f", maximum(mine.rhat)))
    end
    write_csv(joinpath(dir, "ess.csv"), ess)
    write_csv(joinpath(dir, "convergence.csv"), convergence)
    if !isempty(nuts_meta)
        nuts_meta.retained_transitions = retained
        nuts_meta.retained_gradients = kept_gradients
        write_csv(joinpath(dir, "nuts_chains.csv"), nuts_meta)
    end
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

"""
    run_application(R, build)

Runs the stages of the settings `R` (`settings`). `build()` loads the data and returns the
application: `names` of the monitored quantities, `info` (size of the problem), `init(c)`
(initial state of chain c of every sampler), `sweep!(state, sampler, rng)`,
`refresh!(state)` every `refresh_every` sweeps (recomputes cached quantities), `monitor`,
`nuts_target()`, `nuts_start(state)` (NUTS position and initial inverse metric: the
conditional variances there), `nuts_monitor(x)`, and the sweeps and gradient evaluations
timed by the stage `cost`. It is not called for the stage `summary`.
"""
function run_application(R, build)
    dir = mkpath(R.out)
    foreach(d -> mkpath(joinpath(dir, d)), ("raw", "state"))
    say("[$(R.app)] stages: ", join(R.stages, ", "), "; output: $dir; $(Threads.nthreads()) threads")
    if any(in(("chains", "nuts", "cost")), R.stages)
        t = @elapsed A = build()
        say("[$(R.app)] data and model loaded in $(round(t; digits = 1)) s: ",
            join(["$k = $v" for (k, v) in pairs(A.info)], ", "))
        write_csv(joinpath(dir, "problem.csv"), DataFrame([A.info]))
        write(joinpath(dir, "raw", "names.txt"), join(A.names, "\n") * "\n")
        "chains" in R.stages && stage_chains(R, A, dir)
        "nuts" in R.stages && stage_nuts(R, A, dir)
        "cost" in R.stages && stage_cost(R, A, dir)
    end
    "summary" in R.stages && stage_summary(R, dir)
    say("[$(R.app)] done")
end
