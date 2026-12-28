# Crossed random effects model on the InstEval data: GS, AG and NUTS (first block of the
# table of the applications, and the tables of the supplement).
#
# Model (model.jl): y_s ~ N(a⁽⁰⁾ + Σ_k a⁽ᵏ⁾_{i_k(s)}, 1/τ₀), a⁽ᵏ⁾_j ~ N(0, 1/τ_k), flat priors
# on a⁽⁰⁾ and on the standard deviations τ_k^{-1/2}; K = 5 factors (student, lecturer,
# studage, lectage, department) with 2972, 1128, 4, 6 and 14 levels, n = 73,421 ratings.
# Monitored quantities: a⁽⁰⁾, the means ā⁽ᵏ⁾ of the effects of each factor, and the standard
# deviations σ₀, …, σ₅.
#
# Settings of the paper: N = 10⁶ iterations per chain for every sampler, 5 chains, AG with
# h = π and γ ∈ {0.1, 0.01, 0.001} (the table of the main text shows γ = 0.01), chains
# started at a⁽⁰⁾ = ȳ, effects ~ N(0, 0.1²), τ = 1. Protocol, stages, options and output
# files: see the header of utils/applications.jl.
#
#   julia -t 8 crossed_effects/run.jl                      # everything (≈ 2 h with 8 threads; 1.8 GB of chains)
#   julia -t 8 crossed_effects/run.jl --sweeps=20000       # a quick run
#
# Chains for the trace figure (applications_summary/traces.jl runs this):
#   julia -t 8 crossed_effects/run.jl --start=far --sweeps=10000 --samplers=GS,AG --gammas=0.01 \
#         --stage=chains --output=results/traces/crossed

include(joinpath(@__DIR__, "..", "utils", "applications.jl"))
include(joinpath(@__DIR__, "model.jl"))
const CA = CrossedModel

const R = settings(; app = :crossed, id = 1, sweeps = (GS = 10^6, AG = 10^6, NUTS = 10^6),
                   starts = ("cold", "far"), ess = "chain_mean")

function build()
    P = CA.load_insteval()
    return (; names = CA.monitor_names(P),
            info = (n = P.N, d = CA.nuts_dim(P), levels = join(P.I, " ")),
            init = c -> R.start == "far" ? CA.far_state(P, init_rng(R, c)) : CA.cold_state(P, init_rng(R, c)),
            sweep! = (st, S, rng) -> CA.sweep!(st, P, S, rng),
            refresh! = st -> CA.refresh!(st, P), refresh_every = 1000,
            monitor = CA.monitor,
            nuts_target = () -> NB.Target(CA.logpost_grad_closure(P), CA.nuts_dim(P)),
            nuts_start = st -> (x = CA.nuts_position(st); (x, CA.nuts_jacobi_minv(P, x))),
            nuts_monitor = x -> CA.nuts_monitor(P, x),
            cost_sweeps = 500, cost_gradients = 2000)
end

run_application(R, build)
