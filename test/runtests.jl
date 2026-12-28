# Tests of the samplers and of the models (about one minute):
#
#   julia --project=. test/runtests.jl
#
#   1. the five samplers on a Gaussian target: stationary covariance, and the mean of one
#      sweep against the closed-form autoregressive matrix;
#   2. the Gaussianizing maps of the Gamma and truncated-normal full conditionals;
#   3. GS and AG on a truncated Gaussian: same means;
#   4. the three models with real data: gradient of the log posterior used by NUTS against
#      finite differences, and GS against AG on a small crossed model;
#   5. simulated matrix factorization: the chains advanced together by run.jl against the
#      single-chain sweep of the model.

using Test, Random, LinearAlgebra, Statistics
using AcceleratedGibbs

const ROOT = normpath(joinpath(@__DIR__, ".."))

"""Largest relative error of the gradient of `f(x) -> (value, gradient)` against central differences."""
function gradient_error(f, x; step = 1e-5, coordinates = eachindex(x))
    _, g = f(x)
    g = copy(g)
    worst = 0.0
    for j in coordinates
        e = zeros(length(x)); e[j] = step * max(1.0, abs(x[j]))
        numeric = (first(f(x .+ e)) - first(f(x .- e))) / (2e[j])
        worst = max(worst, abs(numeric - g[j]) / max(1.0, abs(g[j])))
    end
    return worst
end

@testset "AcceleratedGibbs" begin

@testset "Gaussian target: the five samplers" begin
    rng = Xoshiro(1)
    d = 4
    B = randn(rng, d, d)
    Q = B'B + I
    Σ, μ = inv(Q), [1.0, -2.0, 0.5, 3.0]
    samplers = (GS(), DSGS(), AG(1.2, 0.7), DSAG(1.2, 0.7), RSAG(1.2, 0.7))
    @testset "stationary distribution: $(nameof(typeof(S)))" for S in samplers
        C = GaussianChain(S, Q, μ .+ 1; μ, rng)
        X = sample!(C, 200_000; rng)
        @test maximum(abs, vec(mean(X; dims = 1)) .- μ) < 0.03
        @test maximum(abs, cov(X) .- Σ) < 0.03
    end
    @testset "mean of a sweep = closed-form matrix: $(nameof(typeof(S)))" for S in samplers
        x0, v0 = μ .+ [1.0, -1.0, 2.0, 0.5], [0.3, -0.8, 1.1, 0.2]
        reversible = S isa Union{GS,DSGS}
        z0 = reversible ? x0 .- μ : vcat(x0 .- μ, v0)
        A = ar_matrix(S, Q)
        expected = S isa RSAG ? A^d * z0 : A * z0           # RS-AG: d independent random updates
        n, total = 40_000, zeros(length(z0))
        for _ in 1:n
            C = GaussianChain(S, Q, x0; μ, v = copy(v0))
            sweep!(C, rng)
            total .+= reversible ? C.x .- μ : vcat(C.x .- μ, C.v)
        end
        @test maximum(abs, total ./ n .- expected) < 0.03
        @test spectral_radius(S, Q) < 1
    end
    @test relaxation_time(0.75) == 4
    # a step of the standardised slice leaves N(0, I₂) invariant: E Eᵀ + L Lᵀ = I
    a, b, c, e, l11, l21, l22 = uld_slice_coefficients(1.0, 0.3, 0.9)
    E, L = [a b; c e], [l11 0; l21 l22]
    @test E * E' + L * L' ≈ I
end

@testset "Gaussianizing maps" begin
    for (α, θ, τ) in ((0.7, 1.0, 0.3), (5.0, 2.0, 9.0), (300.0, 0.01, 3.1), (2.0, 1.0, 1e-6), (2.0, 1.0, 60.0))
        y = gamma_gaussianize(τ, α, θ)                      # Gamma(α, scale θ)
        @test gamma_degaussianize(y, α, θ) ≈ τ rtol = 1e-8
    end
    for α in (-30.0, -2.0, 0.0, 1.5, 9.0), y in (-3.0, -1.0, 0.0, 2.0, 5.0)
        lS, lF = tn_logtails(α)
        w = tn_degaussianize(y, α, lS, lF)                  # quantile Φ(y) of N(0, 1) truncated to (α, ∞)
        @test w >= α
        @test tn_gaussianize(w, α, lS, lF) ≈ y atol = 1e-6
    end
    # GS draws of the Gamma update have the right mean; AG leaves it invariant
    rng = Xoshiro(2)
    for S in (GS(), AG(π, 0.3))
        τ, v, total = 2.0, 0.1, 0.0
        for _ in 1:100_000
            τ, v = gamma_update(τ, 3.0, 0.5, v, S, rng)     # Gamma(3, scale 0.5): mean 1.5
            total += τ
        end
        @test total / 100_000 ≈ 1.5 atol = 0.03
    end
end

@testset "Truncated Gaussian: GS and AG" begin
    rng = Xoshiro(3)
    Q = [1.0 0.6 0.2; 0.6 1.0 0.3; 0.2 0.3 1.0]
    means = map((GS(), AG(1.5, 0.5))) do S
        C = TruncatedGaussianChain(S, Q, ones(3); rng)
        total = zeros(3)
        for _ in 1:200_000
            sweep!(C, rng)
            total .+= C.x
        end
        @test all(>(0), C.x)
        total ./ 200_000
    end
    @test maximum(abs, means[1] .- means[2]) < 0.02
end

include(joinpath(ROOT, "utils", "nuts.jl"))

@testset "Crossed effects model" begin
    include(joinpath(ROOT, "crossed_effects", "model.jl"))
    CA = CrossedModel
    rng = Xoshiro(4)
    n = 600
    factors = [rand(rng, 1:12, n), rand(rng, 1:5, n)]
    y = 1.0 .+ randn(rng, 12)[factors[1]] .+ 0.5 .* randn(rng, 5)[factors[2]] .+ randn(rng, n)
    P = CA.CrossedProblem(y, factors, [:f1, :f2])
    st = CA.cold_state(P, Xoshiro(5))
    x = CA.nuts_position(st)
    @test length(x) == CA.nuts_dim(P)
    @test gradient_error(CA.logpost_grad_closure(P), x) < 1e-5
    @test CA.nuts_monitor(P, x) ≈ CA.monitor(st)
    @test all(>(0), CA.nuts_jacobi_minv(P, x))
    # GS and AG have the same posterior means of the monitored quantities
    means = map((GS(), AG(Float64(π), 0.1))) do S
        s, total = CA.cold_state(P, Xoshiro(6)), zeros(length(CA.monitor_names(P)))
        for t in 1:60_000
            CA.sweep!(s, P, S, rng)
            t > 10_000 && (total .+= CA.monitor(s))
        end
        r = copy(s.r)
        CA.refresh!(s, P)
        @test s.r ≈ r                                       # cached residual
        total ./ 50_000
    end
    @test maximum(abs, means[1][[1, 4, 5, 6]] .- means[2][[1, 4, 5, 6]]) < 0.08    # a⁽⁰⁾ and the σ's
end

@testset "Probit model" begin
    include(joinpath(ROOT, "probit", "model.jl"))
    PA = ProbitModel
    P = PA.build_probit(; N = 3000)
    st = PA.initial_state(P, Xoshiro(7))
    @test length(PA.monitor_names(P)) == P.p + length(P.blocks)
    x = PA.nuts_position(st, P)
    f = PA.logpost_grad_closure(P)
    @test gradient_error(f, x; coordinates = vcat(1:5, (P.p - 3):length(x))) < 1e-5
    @test PA.nuts_monitor(P, x) ≈ PA.monitor(st, P)
    rng = Xoshiro(8)
    for S in (GS(), AG(Float64(π), 0.01))
        s = PA.initial_state(P, Xoshiro(7))
        for _ in 1:30
            PA.sweep!(s, P, S, rng)
        end
        @test all(isfinite, PA.monitor(s, P))
        @test all(>(0), s.z .* P.s)                         # zᵢ on the side of yᵢ
        @test s.r ≈ s.z .- P.V * s.θ
    end
    far = PA.initial_state(P, Xoshiro(7); far = true)
    @test far.θ[findfirst(==("(Intercept)"), P.names)] == 3
end

@testset "Matrix factorization model (MovieLens)" begin
    include(joinpath(ROOT, "matrix_factorization_movielens", "model.jl"))
    MF = MovieLensModel
    rng = Xoshiro(9)
    users, movies = 30, 20
    pairs = [(u, m) for u in 1:users for m in 1:movies if rand(rng) < 0.4]
    raw = (user = Int32[p[1] for p in pairs], movie = Int32[p[2] for p in pairs],
           rating = Float32.(3 .+ randn(rng, length(pairs))))
    P = MF.MFProblem(raw, 2)
    st = MF.cold_state(P, Xoshiro(10))
    x = MF.nuts_position(st)
    @test length(x) == MF.nuts_dim(P)
    @test gradient_error(MF.logpost_grad_closure(P), x) < 1e-5
    @test MF.nuts_monitor(P, x) ≈ MF.monitor(st)
    for S in (GS(), AG(Float64(π), 0.1))
        s = MF.cold_state(P, Xoshiro(10))
        for _ in 1:200
            MF.sweep!(s, P, S, rng)
        end
        rss, rsum = s.rss, s.rsum
        MF.refresh!(s, P)
        @test s.rss ≈ rss rtol = 1e-8                        # cached residual sums
        @test s.rsum ≈ rsum atol = 1e-6
        @test all(isfinite, MF.monitor(s))
    end
end

@testset "Simulated matrix factorization: chains advanced together" begin
    saved = copy(ARGS)
    empty!(ARGS)
    push!(ARGS, "none", "--output=" * mktempdir())
    include(joinpath(ROOT, "matrix_factorization_simulated", "run.jl"))
    empty!(ARGS)
    append!(ARGS, saved)
    for (r, G) in ((1, 100), (2, 200)), m in ("GS", "AG")
        D, truth = PM.simulate(r, G; seed = G)
        S = m == "GS" ? GS() : AG(AG_H, 0.2)
        R = Repetition(D, truth, r, G, m, 3)
        extend!(R, D, S, 100)
        worst = 0.0
        for c in 1:CHAINS
            st = PM.PMFState(D, truth.u, truth.v, 1.0, Xoshiro(seed_of(r, G, "init", c, 3)))
            rng = Xoshiro(seed_of(r, G, m, c, 3))
            for t in 1:100
                PM.sweep!(st, D, S, rng)
                worst = max(worst, maximum(abs.(PM.monitor(st) .- view(R.X, t, :, c))))
            end
        end
        @test worst < 1e-10
    end
end

end
