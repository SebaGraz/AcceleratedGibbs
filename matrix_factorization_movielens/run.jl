# Bayesian matrix factorization of the MovieLens 32M ratings: GS, AG and NUTS (third block
# of the table of the applications, and the tables of the supplement).
#
# Model (model.jl): y_s ~ N(μ + a_i + b_j + u_iᵀv_j, 1/τ₀) with rank 5, a_i ~ N(0, 1/τ_a),
# b_j ~ N(0, 1/τ_b), u_i, v_j ~ N(0, τ_F⁻¹ I₅), flat priors on μ and on the standard
# deviations; n = 32,000,204 ratings of 200,948 users on 84,432 movies, d = 1,712,285.
# Monitored quantities (invariant under rotations of the factors): μ, ā, b̄, ūᵀv̄, the root
# mean square of UVᵀ, and the standard deviations σ₀, σ_a, σ_b, σ_F.
#
# Data: data/MovieLens/ml-32m/ratings.csv (see the README for the download). The first run
# reads the CSV and keeps a binary copy next to it.
#
# Settings of the paper: 5 chains; N = 4.5·10⁴ iterations per chain for GS and AG (h = π,
# γ ∈ {0.1, 0.01, 0.001}; the table of the main text shows γ = 0.1) and N = 1.5·10⁵
# gradient evaluations for NUTS. Chains started at μ = ȳ, biases and factors ~ N(0, 0.1²),
# τ = 1. Protocol, stages, options and output files: see the header of
# utils/applications.jl.
#
# Time on one core: about 1.3 s per sweep of GS or AG and 0.34 s per gradient evaluation of
# NUTS, that is about 16 hours for a chain of GS or AG and 46 hours for a chain of NUTS (32
# of them for its warm-up, about 3.4·10⁵ gradient evaluations). The run is meant for a
# machine with one core per chain (20 chains of GS and AG, then 5 of NUTS).
#
#   julia -t 25 matrix_factorization_movielens/run.jl
#   julia -t 8 matrix_factorization_movielens/run.jl --frac=0.01 --sweeps=300    # a quick run on 1% of the movies
#
# Chains for the trace figure (applications_summary/traces.jl runs this):
#   julia -t 2 matrix_factorization_movielens/run.jl --sweeps=1000 --chains=1 --samplers=GS,AG --gammas=0.1 \
#         --stage=chains --output=results/traces/movielens

include(joinpath(@__DIR__, "..", "utils", "applications.jl"))
include(joinpath(@__DIR__, "model.jl"))
const MF = MovieLensModel

const R = settings(; app = :movielens, id = 3, sweeps = (GS = 45_000, AG = 45_000, NUTS = 150_000),
                   ess = "pooled", extra_flags = ["frac"])
const RANK = 5
# --frac=f: a random fraction f of the movies, with all their ratings (tests)
const FRAC = parse(Float64, option("frac", "1.0"))

function build()
    P = MF.load_movielens_mf(RANK; frac = FRAC)
    return (; names = MF.MONITOR_NAMES,
            info = (n = P.N, d = MF.nuts_dim(P), users = P.U, movies = P.M, rank = RANK, frac = FRAC),
            init = c -> MF.cold_state(P, init_rng(R, c)),
            sweep! = (st, S, rng) -> MF.sweep!(st, P, S, rng),
            refresh! = st -> MF.refresh!(st, P), refresh_every = 100,
            monitor = MF.monitor,
            nuts_target = () -> NB.Target(MF.logpost_grad_closure(P), MF.nuts_dim(P)),
            nuts_start = st -> (x = MF.nuts_position(st); (x, MF.nuts_jacobi_minv(P, x))),
            nuts_monitor = x -> MF.nuts_monitor(P, x),
            cost_sweeps = 10, cost_gradients = 60)
end

run_application(R, build)
