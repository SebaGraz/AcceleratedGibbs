# Tables of the applications with real data, from the summary files written by
# crossed_effects/run.jl, probit/run.jl and matrix_factorization_movielens/run.jl
# (convergence.csv, ess.csv, cost.csv, problem.csv, nuts_chains.csv in results/<application>).
# No sampler is run and no chain is read.
#
#   julia applications_summary/tables.jl [--select=crossed:0.01,probit:0.01,movielens:0.1]
#         [--crossed=<folder>] [--probit=<folder>] [--movielens=<folder>] [--output=<folder>]
#
# Writes, in results/applications_summary (tabulars, without captions):
#
#   applications.tex            table of the main text: for each application the rows GS,
#                               NUTS and one AG (the friction of --select, chosen by hand);
#   convergence_supp.tex        supplement: convergence times of GS, NUTS and every AG;
#   crossed_insteval_supp.tex   supplement: ESS of every monitored quantity, for the samplers
#   probit_voter_supp.tex       that have converged within the burn-in (probit: the mean
#   mf_movielens_supp.tex       over the levels for each set of random effects);
#   nuts_settings.tex           supplement: warm-up, step size and tree sizes of NUTS;
#   summary.txt                 the same numbers as text.
#
# Columns. "Convergence time": î_{1.01} in iterations and the time these iterations take on
# one core (î_{1.01} × seconds per iteration of cost.csv; seconds for the crossed model,
# minutes for probit, hours for MovieLens; the warm-up of NUTS is not counted). When
# R̂ < 1.01 is not reached within the N iterations of the sampler: (> N) and (> the time of
# N iterations). "ESS per 10³ iterations" and "ESS per second" (the first divided by the
# seconds per 10³ iterations), with the columns of the main table
#
#   crossed     worst over all the monitored quantities, median of ā⁽¹⁾…ā⁽⁵⁾, median of σ₀…σ₅
#   probit      worst and median over the coefficients θ, median over the precisions τ_k
#               (monitored as σ_k = τ_k^{-1/2}: the rank-normalised ESS is the same)
#   MovieLens   worst over all, median of μ, ā, b̄, ūᵀv̄, ‖UVᵀ‖rms, median of the four σ
#
# A sampler that has not converged within the burn-in (î_{1.01} > N/3) has NaN in place of
# its ESS in the main table and is left out of the ESS tables of the supplement.
#
# An ESS or a time is printed with one decimal digit (126.4); below 1 with two significant
# digits (0.0012); the convergence times in full, with commas in the thousands.

include(joinpath(@__DIR__, "..", "utils", "setup.jl"))
using CSV, DataFrames, Printf, Statistics

const APPS = (:crossed, :probit, :movielens)
const FOLDER = Dict(app => abspath(option(String(app), joinpath(RESULTS_ROOT, String(app)))) for app in APPS)
const OUT = mkpath(abspath(option("output", joinpath(RESULTS_ROOT, "applications_summary"))))
const SELECTED = let d = Dict(:crossed => "0.01", :probit => "0.01", :movielens => "0.1")
    for item in split(option("select", ""), ","; keepempty = false)
        app, g = split(item, ":")
        haskey(d, Symbol(app)) || error("--select: unknown application $app")
        d[Symbol(app)] = g
    end
    d
end
const NAME = (crossed = "Crossed", probit = "Probit", movielens = "MF")
const TITLE = (crossed = "Crossed random effects", probit = "Probit regression", movielens = "Matrix factorization")
const DATASET = (crossed = "Crossed random effects (InstEval)", probit = "Probit regression (voter data)",
                 movielens = "Matrix factorization (MovieLens)")
const TIME_UNIT = (crossed = ("seconds", "s", 1.0), probit = ("minutes", "min", 60.0), movielens = ("hours", "h", 3600.0))
const MEASURES = (per1000 = "ESS per \$10^3\$ iterations", persec = "ESS per second")
# Columns of the main table: (statistic over the quantities, quantities)
const θ_names = !startswith("sigma[")
const COLUMNS = (
    crossed = [(:min, :all), (:median, ["abar$k" for k in 1:5]), (:median, ["sigma$k" for k in 0:5])],
    probit = [(:min, θ_names), (:median, θ_names), (:median, startswith("sigma["))],
    movielens = [(:min, :all), (:median, ["mu", "abar", "bbar", "uvbar", "uv_rms"]),
                 (:median, ["sigma0", "sigma_a", "sigma_b", "sigma_F"])],
)
# Quantities of the ESS tables of the supplement, with their headers
const QUANTITIES = (
    crossed = vcat("a0" => "\$a^{(0)}\$", ["abar$k" => "\$\\bar a^{($k)}\$" for k in 1:5], ["sigma$k" => "\$\\sigma_$k\$" for k in 0:5]),
    movielens = ["mu" => "\$\\mu\$", "abar" => "\$\\bar a\$", "bbar" => "\$\\bar b\$",
                 "uvbar" => "\$\\bar u^{\\mathsf T}\\bar v\$", "uv_rms" => "\$\\|UV^{\\mathsf T}\\|_{\\mathrm{rms}}\$",
                 "sigma0" => "\$\\sigma_0\$", "sigma_a" => "\$\\sigma_a\$", "sigma_b" => "\$\\sigma_b\$", "sigma_F" => "\$\\sigma_F\$"],
)
const PROBIT_FIXED = ["(Intercept)" => "intercept", "z_inc" => "ind.\\ income", "z_incstt" => "state income",
                      "z_trnprv" => "prev.\\ turnout"]
const PROBIT_SETS = ["age" => "age", "eth" => "ethnicity", "stt" => "state", "inc" => "income",
                     "age&eth" => "age\$\\times\$ethnicity", "age&stt" => "age\$\\times\$state",
                     "age&inc" => "age\$\\times\$income", "eth&stt" => "ethnicity\$\\times\$state",
                     "eth&inc" => "ethnicity\$\\times\$income", "stt&inc" => "state\$\\times\$income"]

# ---------------------------------------------------------------------------
# Results of an application
# ---------------------------------------------------------------------------

"""
Samplers of an application (GS, NUTS, the AG by decreasing γ), each with its convergence
time `i` (Inf: not reached), iterations `sweeps`, seconds per 10³ iterations `s1000`, and
ESS per 10³ iterations and per second by quantity (`late`: not converged, no ESS).
"""
function load(app)
    dir = FOLDER[app]
    file(name) = (f = joinpath(dir, name); isfile(f) ? f : error("$f not found: run the application first (all its stages)"))
    read(name) = CSV.read(file(name), DataFrame; types = Dict(:method => String, :name => String), validate = false)
    E, C, cost = read("ess.csv"), read("convergence.csv"), read("cost.csv")
    order(m) = m == "GS" ? (0, 0.0) : m == "NUTS" ? (1, 0.0) : (2, -parse(Float64, m[4:end]))
    samplers = map(sort(collect(eachrow(C)); by = c -> order(c.method))) do c
        m = c.method
        k = findfirst(==(startswith(m, "AG") ? "AG" : m), cost.method)
        k === nothing && error("no time per iteration of $m in $(joinpath(dir, "cost.csv")): run the stage cost")
        s1000 = cost.s_per_1000[k]
        r = E[E.method .== m, :]
        per1000 = Dict(zip(r.name, Float64.(r.ess_per_1000)))
        ag = startswith(m, "AG-")
        (; method = m, ag, gamma = ag ? m[4:end] : "", tex = ag ? "AG (\$\\gamma=$(m[4:end])\$)" : m, s1000, per1000,
         persec = Dict(n => v / s1000 for (n, v) in per1000), i = Float64(c.i_1_01), sweeps = Int(c.sweeps),
         burn = Int(c.burn), late = !c.converged, slowest = String(c.slowest_quantity))
    end
    main = findfirst(s -> s.ag && s.gamma == SELECTED[app], samplers)
    main === nothing && error("[$app] no AG with γ = $(SELECTED[app]) in $dir (--select)")
    [s.method for s in samplers[1:min(2, end)]] == ["GS", "NUTS"] ||
        error("[$app] the tables need GS, NUTS and AG: $dir has $(join([s.method for s in samplers], ", "))")
    return (; app, dir, samplers, main = samplers[main], names = unique(E.name),
            d = only(CSV.read(file("problem.csv"), DataFrame).d))
end

group(R, g) = g === :all ? R.names : g isa Function ? filter(g, R.names) : g
"""ESS of sampler `s` over the quantities `g`: smallest, median or mean."""
function ess_value(R, s, field, (stat, g))
    v = [getfield(s, field)[n] for n in group(R, g)]
    return stat === :min ? minimum(v) : stat === :mean ? mean(v) : median(v)
end

# ---------------------------------------------------------------------------
# Formats
# ---------------------------------------------------------------------------

"""Integer with commas between groups of three digits (from `from` digits on)."""
function commas(n; from = 4)
    s = string(n)
    length(s) < from && return s
    parts = String[]
    while length(s) > 3
        pushfirst!(parts, s[end-2:end])
        s = s[1:end-3]
    end
    return join(vcat(s, parts), "{,}")
end

"""Two significant digits."""
function fmt2(x)
    isnan(x) && return "NaN"
    isinf(x) && return "\$\\infty\$"
    x == 0 && return "0"
    r = round(x; sigdigits = 2)
    r >= 100 && return commas(round(Int, r))
    return Printf.format(Printf.Format("%.$(max(0, 1 - floor(Int, log10(r))))f"), r)
end

"""One decimal digit (126.4); below 1, two significant digits (0.0012)."""
function fmt1(x)
    isfinite(x) && x >= 1 || return fmt2(x)
    whole, decimals = split(Printf.format(Printf.Format("%.1f"), x), ".")
    return commas(parse(Int, whole)) * "." * decimals
end

"""N as a multiple of a power of ten when it is one."""
function power_tex(n)
    e = floor(Int, log10(n))
    m = n / 10.0^e
    round(m; digits = 2) == m || return commas(n; from = 5)
    return (m == 1 ? "" : (isinteger(m) ? string(Int(m)) : string(m)) * "\\cdot") * "10^{$e}"
end

row(cells) = join(cells, " & ") * " \\\\"
bold(c) = "\\bfseries\\boldmath " * c
plain(s) = replace(s, "\$" => "", "{,}" => ",", "\\cdot" => "·", "\\," => " ", "\\mathrm" => "", "{" => "", "}" => "", "(" => "", ")" => "")

"""Time that `n` iterations of sampler `s` take on one core, in the unit of the application."""
time_of(R, s, n) = n * s.s1000 / 1e3 / TIME_UNIT[R.app][3]

"""
î_{1.01} of `s` and its time, as text (`unit`: with the unit in the cell); (> N) and (> the
time of the N iterations) when R̂ < 1.01 is not reached.
"""
function convergence_time(R, s; unit = false)
    u = unit ? "\\," * (isinf(s.i) ? "\\mathrm{$(TIME_UNIT[R.app][2])}" : TIME_UNIT[R.app][2]) : ""
    isinf(s.i) && return "\$(>" * power_tex(s.sweeps) * ")\$", "\$(>" * fmt1(time_of(R, s, s.sweeps)) * u * ")\$"
    return commas(Int(s.i)), fmt1(time_of(R, s, s.i)) * u
end

# ---------------------------------------------------------------------------
# Table of the main text
# ---------------------------------------------------------------------------

function main_table(io, Rs)
    m = length(MEASURES)
    println(io, "% GS, NUTS and AG (h = π) in the three applications: ",
            join(["$(R.app): " * join(["$(s.method) N = $(s.sweeps)" for s in (R.samplers[1], R.samplers[2], R.main)], ", ") for R in Rs], "; "),
            ". Burn-in N/3. Written by applications_summary/tables.jl.")
    println(io, "\\begin{tabular}{llrr", "r"^(3m), "}\n\\toprule")
    println(io, " &  & \\multicolumn{2}{c}{Convergence time} & ", join(["\\multicolumn{3}{c}{$title}" for title in MEASURES], " & "), " \\\\")
    println(io, "\\cmidrule(lr){3-4}", join(["\\cmidrule(lr){$(5 + 3(j - 1))-$(4 + 3j)}" for j in 1:m]))
    println(io, row(vcat("Model", "Scheme", "\$\\hat i_{1.01}\$", "time", repeat(["worst", "median", "median \$\\sigma\$"], m))), "\n\\midrule")
    for (i, R) in enumerate(Rs)
        i > 1 && println(io, "\\addlinespace")
        for (j, s) in enumerate((R.samplers[1], R.samplers[2], R.main))
            ess = s.late ? ["\\multicolumn{$(3m)}{c}{NaN}"] :
                  [fmt1(ess_value(R, s, f, c)) for f in keys(MEASURES) for c in COLUMNS[R.app]]
            println(io, row(vcat(j == 1 ? "\\textbf{$(NAME[R.app])}" : "", s.tex, convergence_time(R, s; unit = true)..., ess)))
        end
    end
    println(io, "\\bottomrule\n\\end{tabular}")
end

# ---------------------------------------------------------------------------
# Tables of the supplement
# ---------------------------------------------------------------------------

"""Convergence times: î_{1.01} and its time for each application, on two rows, one column per sampler."""
function convergence_table(io, Rs)
    gammas = [s.gamma for s in first(Rs).samplers if s.ag]
    all(R -> [s.gamma for s in R.samplers if s.ag] == gammas, Rs) ||
        error("the applications were not run with the same frictions of AG: " *
              join(["$(R.app) γ = " * join([s.gamma for s in R.samplers if s.ag], ", ") for R in Rs], "; "))
    println(io, "\\begin{tabular}{ll", "r"^(2 + length(gammas)), "}\n\\toprule")
    println(io, " &  &  &  & \\multicolumn{$(length(gammas))}{c}{AG, \$\\gamma=\$} \\\\\n\\cmidrule(lr){5-$(4 + length(gammas))}")
    println(io, row(vcat("Application", "", "GS", "NUTS", ["\$$g\$" for g in gammas])), "\n\\midrule")
    for (k, R) in enumerate(Rs)
        k > 1 && println(io, "\\addlinespace")
        for (j, (name, what)) in enumerate(((TITLE[R.app], "\$\\hat i_{1.01}\$"),
                                            ("(\$N=$(power_tex(R.main.sweeps))\$)", TIME_UNIT[R.app][1])))
            println(io, row(vcat(name, what, [(c = convergence_time(R, s)[j]; s === R.main ? bold(c) : c) for s in R.samplers])))
        end
    end
    println(io, "\\bottomrule\n\\end{tabular}")
end

"""One row per sampler that has converged and one column per monitored quantity, a panel per measure."""
function by_sampler_table(io, R)
    Q = QUANTITIES[R.app]
    first.(Q) == R.names || error("[$(R.app)] the monitored quantities are not those of the table")
    println(io, "\\begin{tabular}{l", "r"^length(Q), "}\n\\toprule")
    println(io, row(vcat("Scheme", last.(Q))))
    for (field, title) in pairs(MEASURES)
        println(io, "\\midrule\n\\multicolumn{$(length(Q) + 1)}{l}{\\emph{$title}} \\\\")
        for s in R.samplers
            s.late && continue
            cells = vcat(s.tex, [fmt1(getfield(s, field)[n]) for n in first.(Q)])
            println(io, row(s === R.main ? bold.(cells) : cells))
        end
    end
    println(io, "\\bottomrule\n\\end{tabular}")
end

"""
Probit: the four fixed effects, for each set of random effects the mean of the ESS over its
levels, and the precisions; for each measure one column per sampler that has converged.
"""
function probit_table(io, R)
    levels(set) = filter(startswith(set * "["), R.names)
    blocks = ["Fixed effects" => [(name, (:min, [n])) for (n, name) in PROBIT_FIXED],
              "Random effects \$a^{(k)}\$: mean of the ESS over the \$I_k\$ levels" =>
                  [(name, (:mean, levels(set))) for (set, name) in PROBIT_SETS],
              "Precisions \$\\tau_k\$" => [(name, (:min, ["sigma[$set]"])) for (set, name) in PROBIT_SETS]]
    sort(reduce(vcat, [last(last(r)) for (_, rows) in blocks for r in rows])) == sort(R.names) ||
        error("[probit] the rows of the table do not cover the monitored quantities")
    S = filter(s -> !s.late, R.samplers)
    k = length(S)
    k == 0 && return println(io, "% no sampler has converged within the burn-in")
    heads = [s.ag ? (s === R.main ? bold("AG, \$\\gamma=$(s.gamma)\$") : "AG, \$\\gamma=$(s.gamma)\$") : s.tex for s in S]
    println(io, "\\begin{tabular}{l", "r"^k, "@{\\hspace{14pt}}", "r"^k, "}\n\\toprule")
    println(io, " & ", join(["\\multicolumn{$k}{c}{$title}" for title in MEASURES], " & "), " \\\\")
    println(io, "\\cmidrule(lr){2-$(k + 1)}\\cmidrule(lr){$(k + 2)-$(2k + 1)}")
    println(io, row(vcat("Quantity", heads, heads)))
    cell(s, field, r) = (c = fmt1(ess_value(R, s, field, r)); s === R.main ? bold(c) : c)
    for (j, (title, rows)) in enumerate(blocks)
        println(io, j == 1 ? "\\midrule" : "\\addlinespace", "\n\\multicolumn{$(2k + 1)}{l}{\\emph{$title}} \\\\")
        for (name, r) in rows
            println(io, row(vcat("\\quad " * name, [cell(s, field, r) for field in keys(MEASURES) for s in S])))
        end
    end
    println(io, "\\bottomrule\n\\end{tabular}")
end

"""NUTS: warm-up, step size and leapfrog steps per transition (ranges over the chains)."""
function nuts_table(io, Rs)
    range_of(v; digits = nothing) = (f = x -> digits === nothing ? string(x) : string(round(x; sigdigits = digits));
                                     minimum(v) == maximum(v) ? f(minimum(v)) : f(minimum(v)) * "--" * f(maximum(v)))
    println(io, "% NUTS: ranges over the chains. The gradient evaluations of the warm-up are not counted in N.")
    println(io, "\\begin{tabular}{lrrrrr}\n\\toprule")
    println(io, " & \\multicolumn{2}{c}{Warm-up} & step size & leapfrog steps & kept \\\\\n\\cmidrule(lr){2-3}")
    println(io, row(["Application", "transitions", "gradient evaluations", "after warm-up", "per transition", "transitions"]), "\n\\midrule")
    for R in Rs
        f = joinpath(R.dir, "nuts_chains.csv")
        isfile(f) || continue
        T = CSV.read(f, DataFrame)
        steps = any(ismissing, T.n_steps_min) ? "--" : range_of(vcat(T.n_steps_min, T.n_steps_max))
        println(io, row([DATASET[R.app], range_of(T.warmup_transitions), range_of(T.warmup_gradients),
                         range_of(T.step_size; digits = 2), steps, range_of(T.retained_transitions)]))
    end
    println(io, "\\bottomrule\n\\end{tabular}")
end

# ---------------------------------------------------------------------------

function summary(io, Rs)
    for R in Rs
        unit = TIME_UNIT[R.app][1]
        println(io, "== $(R.app): d = $(R.d); AG of the main text: γ = $(R.main.gamma)")
        for s in R.samplers
            index, time = plain.(convergence_time(R, s))
            println(io, "  ", rpad(s.method, 9), "N = ", rpad(s.sweeps, 8), " î_1.01 = $index ($time $unit; slowest: $(s.slowest); ",
                    plain(fmt2(s.s1000)), " s per 10³ iterations);  ",
                    s.late ? "not converged within the burn-in $(s.burn): no ESS" :
                    "ESS per 10³ iterations: " * join([fmt1(ess_value(R, s, :per1000, c)) for c in COLUMNS[R.app]], " / ") *
                    ", per second: " * join([fmt1(ess_value(R, s, :persec, c)) for c in COLUMNS[R.app]], " / ") *
                    " (worst / median / median σ; smallest: $(last(findmin(s.per1000))))")
        end
    end
end

function main()
    Rs = [load(app) for app in APPS]
    write_table(f, name) = (open(f, joinpath(OUT, name), "w"); println("written: ", joinpath(OUT, name)))
    write_table(io -> main_table(io, Rs), "applications.tex")
    write_table(io -> convergence_table(io, Rs), "convergence_supp.tex")
    write_table(io -> by_sampler_table(io, Rs[1]), "crossed_insteval_supp.tex")
    write_table(io -> probit_table(io, Rs[2]), "probit_voter_supp.tex")
    write_table(io -> by_sampler_table(io, Rs[3]), "mf_movielens_supp.tex")
    write_table(io -> nuts_table(io, Rs), "nuts_settings.tex")
    write_table(io -> summary(io, Rs), "summary.txt")
    summary(stdout, Rs)
end

main()
