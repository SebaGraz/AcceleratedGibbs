# Two-panel illustration of GS and AG with a very small friction (figure of the section
# that introduces the algorithm).
#
#   left, "2d Gaussian"   the bivariate Gaussian with unit variances and correlation
#                         `RHO` = 0.999, in the coordinates (x_1, x_2), with the single
#                         coordinate updates drawn as dotted lines: AG moves across the
#                         long direction;
#   right, "2d projection of 100 dimensional correlated Gaussian"
#                         Case 2 of the Gaussian test targets (d - 1 long directions),
#                         d = 100, η = 10⁵, Haar rotation of seed `HAAR_SEED` = 1,
#                         projected on a plane, twice as wide as the left panel, with the
#                         single coordinate updates drawn as a faint line: AG moves in a
#                         ballistic fashion.
#
# Samplers: GS with the deterministic scan 1, …, d (`DSGS`), AG with h = 5/√ℓ, ℓ the
# largest eigenvalue of Q̄ = D^{-1/2} Q D^{-1/2}. The friction is γ = `FRICTION` = 10⁻³ in
# both panels, below √m/10 (0.0032 on the left, 0.0011 on the right; m the smallest
# eigenvalue of Q̄), so that the velocities are almost not refreshed during the run.
#
# Plane of the right panel: that of the two slowest modes of GS. In the coordinates
# x̄ = D^{1/2} x the sweep of GS is x̄ ← A x̄ + noise, the slowest eigenvalue of A is a
# complex pair, and the plane is spanned by the real and imaginary parts of the
# corresponding eigenvector of A'. With s_1, s_2 the orthonormal directions of that plane
# along which the target is uncorrelated (standard deviations a ≥ b), the axes are v'x and
# w'x with v = D^{1/2} s_1 / a and w = D^{1/2} s_2 / a, the long one horizontal: v'x has
# unit variance and w'x standard deviation b/a = 0.52. The chains start at the left end of
# the one-standard-deviation contour, at the most likely point of R^d with that projection.
#
# In both panels a dot marks the state every `dot_every` sweeps (left: 20 sweeps, every
# sweep; right: 900 sweeps, every 10 sweeps) and consecutive dots are joined by a line; the
# dashed curve is the contour at one standard deviation, at whose end the chains start.
#
# The seeds of the chains are selected (`SEEDS`) by a rule: with the stream
# `Xoshiro(100 seed + 10 c + k)` for panel c and sampler k, the first seed of
# 1, …, `SEARCH_SEEDS` for which the displacement of AG along the long direction is at
# least one standard deviation and the range covered by GS is within its interquartile
# range over the seeds. Seed 1 satisfies it in both panels (with 200 sweeps on the right,
# where about 28 % of the seeds do; the 900 sweeps of the figure continue that chain).
#
#   julia illustration/illustration.jl           # the figure (a few seconds)
#   julia illustration/illustration.jl search    # prints the seeds that satisfy the rule (minutes)
#
# Writes results/illustration/illustration_2d_and_case2.{pdf,png}.

include(joinpath(@__DIR__, "..", "utils", "gaussian_numerics.jl"))

const SWEEPS_CASE2 = 900
const DOT_EVERY_CASE2 = 10
# Limits of the right panel; its two axes do not have the same scale.
const LIMITS_CASE2 = ((-1.2, 1.2), (-1.0, 1.0))
const CONTOUR_SD = (1, 1)            # level of the dashed contour in the two panels
const STEM = joinpath(results_dir("illustration"), "illustration_2d_and_case2")
const RHO = 0.999
const D, KAPPA, HAAR_SEED = 100, 1.0e5, 1
const FRICTION = 1.0e-3
const SWEEPS_2D = 20
const SEARCH_SEEDS = 2000
# Output of `search` with 200 sweeps on the right: seed 1 satisfies the rule in both panels.
const SEEDS = (1, 1)
# (name, colour)
const SAMPLERS = (("GS", SAMPLER_COLORS["GS"]), ("AG", SAMPLER_COLORS["AG"]))
# Line joining the dots, dots, and line of the single coordinate updates (dotted on the
# left; faint and solid on the right, where a sweep has 199 updates of AG).
const LINE_ALPHA, LINE_WIDTH, DOT_ALPHA = 0.85, 3.0, 0.9
const UPDATES_2D = (linestyle = :dot, linewidth = 1.6, linealpha = 0.9)
const UPDATES_CASE2 = (linestyle = :solid, linewidth = 1.0, linealpha = 0.3)

"""Sign convention of a direction: its entry of largest modulus is positive."""
oriented(r) = r[argmax(abs.(r))] < 0 ? -r : r

"""
    slow_gibbs_plane(Q) -> (s_1, s_2, a, b, relaxation time of GS)

Plane of the two slowest modes of the deterministic-scan GS on N(0, Q⁻¹), in the normalised
coordinates x̄ = D^{1/2} x: orthonormal directions `s_1`, `s_2` of the plane along
which the target is uncorrelated, with standard deviations `a ≥ b`.
"""
function slow_gibbs_plane(Q)
    Q̄ = jacobi_normalize(Q)
    F = eigen(Matrix(ar_matrix(DSGS(), Q̄)'))
    order = sortperm(abs.(F.values); rev = true)
    u1, u2 = F.vectors[:, order[1]], F.vectors[:, order[2]]
    V = abs(imag(F.values[order[1]])) > 1e-10 ? [real.(u1) imag.(u1)] : [real.(u1) real.(u2)]
    B = Matrix(qr(V).Q)[:, 1:2]
    Σ = inv(Symmetric(Q̄))
    E = eigen(Symmetric(B' * Σ * B))                 # principal directions of the target in the plane
    S = B * E.vectors[:, [2, 1]]
    return oriented(S[:, 1]), oriented(S[:, 2]), sqrt(E.values[2]), sqrt(E.values[1]),
           relaxation_time(abs(F.values[order[1]]))
end

"""Points of an ellipse with semi-axes `a`, `b` along the unit vectors `e1`, `e2` of the plane."""
function ellipse(a, b, e1, e2, n = 2000)
    t = range(0, 2π; length = n)
    return a .* cos.(t) .* e1[1] .+ b .* sin.(t) .* e2[1], a .* cos.(t) .* e1[2] .+ b .* sin.(t) .* e2[2]
end

"""
The two panels: precision `Q`, the `d × 2` matrix `P` of the coordinates shown, start
`x0`, tuning of AG, unit vector `long` of the long direction in the panel and its
standard deviation `a`, contour, sweeps and sweeps between two dots.
"""
function panels()
    # left: bivariate Gaussian, coordinates (x_1, x_2), long direction (1, 1)/√2
    Q2 = inv([1.0 RHO; RHO 1.0])
    m2, ℓ2 = extrema(eigvals(Symmetric(jacobi_normalize(Q2))))
    diag1, diag2 = [1, 1] ./ sqrt(2), [1, -1] ./ sqrt(2)
    left = (; title = "2d Gaussian", labels = (L"x_1", L"x_2"), Q = Q2, P = [1.0 0.0; 0.0 1.0],
            x0 = [-1.0, -1.0], m = m2, ℓ = ℓ2, h = ag_step_size(ℓ2), γ = FRICTION, long = diag1,
            a = sqrt(1 + RHO),
            contour = ellipse(CONTOUR_SD[1] * sqrt(1 + RHO), CONTOUR_SD[1] * sqrt(1 - RHO), diag1, diag2),
            sweeps = SWEEPS_2D, dot_every = 1, updates = UPDATES_2D, relaxation_gs = relaxation_time(RHO^2),
            limits = nothing)
    # right: Case 2, slow plane of GS, axes v'x = s_1'x̄ and w'x = s_2'x̄
    R = random_rotation(Xoshiro(HAAR_SEED), D)
    Q = Matrix(Symmetric(R * Diagonal(precision_eigenvalues(:all_long_but_one, D, KAPPA)) * R'))
    Q̄ = Symmetric(jacobi_normalize(Q))
    m, ℓ = extrema(eigvals(Q̄))
    sq = sqrt.(diag(Q))
    s_1, s_2, a, b, relaxation_gs = slow_gibbs_plane(Q)
    # v and w share the factor 1/a, so that v'x has unit variance and the scales stay equal
    right = (; title = "2d projection of 100 dimensional correlated Gaussian",
             labels = (L"v^\top x", L"w^\top x"), Q, P = sq .* [s_1 s_2] ./ a,
             x0 = -(Q̄ \ s_1) ./ (a .* sq), m, ℓ, h = ag_step_size(ℓ), γ = FRICTION,
             long = [1.0, 0.0], a = 1.0, short_sd = b / a,
             contour = ellipse(CONTOUR_SD[2] * 1.0, CONTOUR_SD[2] * b / a, [1.0, 0.0], [0.0, 1.0]),
             sweeps = SWEEPS_CASE2, dot_every = DOT_EVERY_CASE2, updates = UPDATES_CASE2, relaxation_gs,
             limits = LIMITS_CASE2)
    return (left, right)
end

"""
    projected_path(name, t, rng; record = true) -> (path, states)

Run the sampler `name` on the panel `t` and return the projection `P'x` at the start and
after each coordinate update (`path`; only the start unless `record`), and at the start and
after every `t.dot_every` sweeps (`states`). The sweeps are those of `sweep!` for `DSGS()`
and `AG(h, γ)`, written out with the coordinate updates of src/gaussian_samplers.jl so
that the path can be recorded after each of them.
"""
function projected_path(name, t, rng; record = true)
    d = length(t.x0)
    S = name == "GS" ? DSGS() : AG(t.h, t.γ)
    C = GaussianChain(S, t.Q, t.x0; rng)                      # AG: v ~ N(0, I) from `rng`
    projection() = (dot(view(t.P, :, 1), C.x), dot(view(t.P, :, 2), C.x))
    path, states = [projection()], [projection()]
    gibbs!(i) = (gibbs_update!(C, i, rng); record && push!(path, projection()))
    ag!(i, coef) = (ag_update!(C, i, coef, rng); record && push!(path, projection()))
    for n in 1:t.sweeps
        if name == "GS"
            foreach(gibbs!, 1:d)
        else
            foreach(i -> ag!(i, S.half), 1:(d - 1))
            ag!(d, S.full)
            foreach(i -> ag!(i, S.half), (d - 1):-1:1)
        end
        n % t.dot_every == 0 && push!(states, projection())
    end
    return path, states
end

chain(t, c, k, seed; record = true) =
    projected_path(SAMPLERS[k][1], t, Xoshiro(100seed + 10c + k); record)

"""
Range covered along the long direction and signed displacement along it, from the
states at the dots, in standard deviations of that direction.
"""
function long_statistics(states, t)
    s = [(u * t.long[1] + w * t.long[2]) / t.a for (u, w) in states]
    return (maximum(s) - minimum(s), s[end] - s[1])
end

"""Seeds of `1:n` that satisfy the rule of the header for the panel `c`, with all the statistics."""
function cherry_picked_seeds(t, c; n = SEARCH_SEEDS)
    S = [[long_statistics(chain(t, c, k, seed; record = false)[2], t) for k in eachindex(SAMPLERS)] for seed in 1:n]
    gs_range = [s[1][1] for s in S]
    lo, hi = quantile(gs_range, 0.25), quantile(gs_range, 0.75)
    return findall(s -> s[2][2] >= 1 && lo <= s[1][1] <= hi, S), S
end

"""About `n` ticks at multiples of a step 1, 2, 3 or 5 times a power of ten."""
function sparse_ticks((lo, hi), n = 2.5)
    raw = (hi - lo) / n
    steps = [s * 10.0^k for k in floor(Int, log10(raw)) .+ (-1:1) for s in (1, 2, 3, 5)]
    step = steps[argmin(abs.(log.(steps ./ raw)))]
    return (ceil(lo / step) * step):step:(floor(hi / step) * step)
end

"""
Limits containing the contour and the paths with a margin of 4 %, widened on one axis
so that the horizontal range is `ratio` times the vertical one (equal scales in a panel
of that shape).
"""
function panel_limits(t, chains, ratio)
    xs = [t.contour[1]; [xy[1] for (path, states) in chains for xy in [path; states]]]
    ys = [t.contour[2]; [xy[2] for (path, states) in chains for xy in [path; states]]]
    (xlo, xhi), (ylo, yhi) = extrema(xs), extrema(ys)
    w, h = 1.08 * (xhi - xlo), 1.08 * (yhi - ylo)
    w, h = max(w, ratio * h), max(h, w / ratio)
    xc, yc = (xlo + xhi) / 2, (ylo + yhi) / 2
    return (xc - w / 2, xc + w / 2), (yc - h / 2, yc + h / 2)
end

function draw_panel(t, chains; ratio, legend)
    fixed = t.limits !== nothing
    xlims, ylims = fixed ? t.limits : panel_limits(t, chains, ratio)
    p = plot(; title = t.title, xlabel = t.labels[1], ylabel = t.labels[2], xlims, ylims,
             xticks = fixed ? (-1:0.5:1) : sparse_ticks(xlims, 2.5 * ratio),
             yticks = fixed ? (-1:0.5:1) : sparse_ticks(ylims, ratio > 1 ? 3.5 : 2.5),
             aspect_ratio = fixed ? :auto : :equal, framestyle = :box, grid = false, legend,
             foreground_color_legend = nothing, background_color_legend = nothing)
    plot!(p, t.contour...; color = GUIDE_COLOR, linestyle = :dash, linewidth = 1.2, label = "")
    for (name, color) in SAMPLERS                 # legend entries, in the order GS, AG
        scatter!(p, Float64[], Float64[]; color, markersize = 5, markerstrokewidth = 0,
                 markeralpha = DOT_ALPHA, label = name)
    end
    # AG first, so that the short path of GS near the start is drawn on top of it
    for k in reverse(eachindex(SAMPLERS))
        (_, color), (path, states) = SAMPLERS[k], chains[k]
        plot!(p, first.(path), last.(path); color, label = "", t.updates...)
        plot!(p, first.(states), last.(states); color, linewidth = LINE_WIDTH, linealpha = LINE_ALPHA,
              label = "")
        scatter!(p, first.(states), last.(states); color, markersize = 5, markerstrokewidth = 0,
                 markeralpha = DOT_ALPHA, label = "")
    end
    start = first(first(first(chains)))
    scatter!(p, [start[1]], [start[2]]; color = :black, marker = :xcross, markersize = 6,
             markerstrokewidth = 2, label = "")
    return p
end

function main(seeds = SEEDS)
    T = panels()
    chains = [[chain(t, c, k, seeds[c]) for k in eachindex(SAMPLERS)] for (c, t) in enumerate(T)]
    # the right panel is twice as wide as the left one
    figure = plot(draw_panel(T[1], chains[1]; ratio = 1.0, legend = :topleft),
                  draw_panel(T[2], chains[2]; ratio = 2.15, legend = false);
                  layout = grid(1, 2; widths = [1 / 3, 2 / 3]), size = (1500, 520),
                  titlefontsize = 13, guidefontsize = 12, tickfontsize = 10, legendfontsize = 11,
                  left_margin = 6Plots.mm, bottom_margin = 6Plots.mm, background_color = :white)
    save_figure(figure, STEM)
    for (c, t) in enumerate(T)
        ρ_ag = spectral_radius(AG(t.h, t.γ), t.Q)
        @printf("%-30s d = %d, m = %.3g, ℓ = %.4g, h = 5/√ℓ = %.3f, γ = %g (√m/10 = %.2g), %d sweeps, a dot every %d, seed %d\n",
                t.title, length(t.x0), t.m, t.ℓ, t.h, t.γ, sqrt(t.m) / 10, t.sweeps, t.dot_every, seeds[c])
        @printf("    relaxation time in sweeps: GS %.0f, AG %.0f\n", t.relaxation_gs, relaxation_time(ρ_ag))
        for (k, (name, _)) in enumerate(SAMPLERS)
            @printf("    %-3s along the long direction, in standard deviations: range %5.2f, displacement %5.2f\n",
                    name, long_statistics(chains[c][k][2], t)...)
        end
    end
end

function search()
    for (c, t) in enumerate(panels())
        seeds, S = cherry_picked_seeds(t, c)
        q(v) = string(round.(quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]); digits = 2))
        for (k, (name, _)) in enumerate(SAMPLERS)
            @printf("%-30s %-3s quantiles 0.1/0.25/0.5/0.75/0.9 over %d seeds: range %s, displacement %s\n",
                    t.title, name, length(S), q([s[k][1] for s in S]), q([s[k][2] for s in S]))
        end
        println("    ", length(seeds), " of ", length(S), " seeds satisfy the rule: ", first(seeds, 10))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    "search" in ARGS ? search() : main()
end
