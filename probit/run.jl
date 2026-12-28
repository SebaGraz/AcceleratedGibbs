# Probit model with random intercepts and pairwise interactions on the voter turnout data:
# GS, AG and NUTS (second block of the table of the applications, and the tables of the
# supplement).
#
# Model (model.jl): yᵢ = 1{zᵢ > 0}, zᵢ ~ N(xᵢᵀβ + Σ_k a⁽ᵏ⁾_{g_k(i)}, 1), β ~ N(0, 10² I),
# a⁽ᵏ⁾_j ~ N(0, 1/τ_k), τ_k ~ Gamma(0.01, 0.01); 4 fixed effects and K = 10 sets of random
# intercepts (age, ethnicity, state, income and their six pairwise interactions): 786
# coefficients θ and 10 precisions, n = 79,148 respondents. GS and AG act on (z, τ, θ);
# NUTS on (θ, log σ) with z integrated out. Monitored quantities: θ and the standard
# deviations σ_k = τ_k^{-1/2} (796 in all).
#
# Settings of the paper: 5 chains; N = 10⁶ iterations per chain for AG (h = π,
# γ ∈ {0.1, 0.01, 0.001}; the table of the main text shows γ = 0.01) and for NUTS, and
# N = 8·10⁶ for GS, which is much slower to converge. Chains started at β = 0, τ_k = 1,
# random intercepts ~ N(0, 1). Protocol, stages, options and output files: see the header
# of utils/applications.jl.
#
# Storage. The chains are stored in single precision (--precision=double: twice the size,
# same results): an AG chain of 10⁶ sweeps takes 3.2 GB. The GS chains are stored every 4th
# sweep (--thin-gs), 6.4 GB each: their autocorrelation times are of the order of 10⁵
# sweeps. In all 48 GB for AG, 32 GB for GS and less than 0.1 GB for NUTS; the room on the
# disk is checked before the chains start.
#
# Time on one core: about 14 s per 10³ sweeps of GS, 24 s per 10³ sweeps of AG and 5.4 s per
# 10³ gradient evaluations of NUTS, that is about 32 hours for a chain of GS, 7 hours for a
# chain of AG and 2 hours for a chain of NUTS (warm-up included). The run is meant for a
# machine with one core per chain (20 chains of GS and AG, then 5 of NUTS).
#
#   julia -t 30 probit/run.jl
#   julia -t 30 probit/run.jl --samplers=AG --gammas=0.01      # one sampler at a time
#   julia -t 8 probit/run.jl --sweeps=2000 --thin-gs=1         # a quick run
#
# Chains for the trace figure (applications_summary/traces.jl runs this):
#   julia -t 8 probit/run.jl --start=far --sweeps=10000 --thin-gs=1 --samplers=GS,AG --gammas=0.01 \
#         --stage=chains --output=results/traces/probit

include(joinpath(@__DIR__, "..", "utils", "applications.jl"))
include(joinpath(@__DIR__, "model.jl"))
const PA = ProbitModel

const R = settings(; app = :probit, id = 6, sweeps = (GS = 8 * 10^6, AG = 10^6, NUTS = 10^6),
                   thin_gs = 4, precision = "single", starts = ("cold", "far"), ess = "pooled",
                   extra_flags = ["rows"])
# --rows=n: a random subsample of n respondents (tests)
const ROWS = (s = option("rows", ""); s == "" ? nothing : parse(Int, s))

function build()
    P = PA.build_probit(; N = ROWS)
    K = length(P.blocks)
    return (; names = PA.monitor_names(P),
            info = (n = P.N, d = P.p + K, coefficients = P.p, precisions = K,
                    levels = join(["$(B.name)=$(B.G)" for B in P.blocks], " "),
                    prior = "Gamma($(P.τ_prior[1]), rate $(P.τ_prior[2]))"),
            init = c -> PA.initial_state(P, init_rng(R, c); far = R.start == "far"),
            sweep! = (st, S, rng) -> PA.sweep!(st, P, S, rng),
            refresh! = st -> PA.refresh!(st, P), refresh_every = 1000,
            monitor = st -> PA.monitor(st, P),
            nuts_target = () -> NB.Target(PA.logpost_grad_closure(P), PA.nuts_dim(P)),
            nuts_start = st -> (PA.nuts_position(st, P), PA.nuts_jacobi_minv(st, P)),
            nuts_monitor = x -> PA.nuts_monitor(P, x),
            cost_sweeps = 200, cost_gradients = 2000)
end

run_application(R, build)
