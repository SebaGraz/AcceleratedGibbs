"""
No-U-Turn sampler baseline for the applications, with AdvancedHMC.jl (the
sampler behind Turing.jl) on hand-coded log densities and gradients: the
multinomial NUTS of Stan with the generalised U-turn criterion
(`Trajectory{MultinomialTS}(Leapfrog(ε), GeneralisedNoUTurn())`, maximum
depth 10), a diagonal metric and Stan's windowed warm-up (`StanHMCAdaptor`,
target acceptance 0.8).

A target is a function `f(x) -> (log π(x), ∇log π(x))` that returns a new
gradient vector (AdvancedHMC keeps it in the phase point). `Target` counts
the calls, so that `run` can stop at a budget of gradient evaluations, and can
refuse calls beyond a hard limit (`GradientLimit`), which caps the warm-up.
"""
module NUTSBaseline

using AdvancedHMC
using AdvancedHMC: transition, sample_init, stat
using LogDensityProblems
using Random
using Statistics

struct Target{F}
    f::F
    d::Int
    ngrad::Base.RefValue{Int}
    limit::Base.RefValue{Int}       # no gradient evaluation beyond this count
end
Target(f, d::Int) = Target(f, d, Ref(0), Ref(typemax(Int)))

"""Thrown by a `Target` asked for a gradient evaluation beyond its `limit`."""
struct GradientLimit <: Exception end

LogDensityProblems.dimension(T::Target) = T.d
LogDensityProblems.capabilities(::Type{<:Target}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(T::Target, x) = first(T.f(x))
function LogDensityProblems.logdensity_and_gradient(T::Target, x)
    T.ngrad[] >= T.limit[] && throw(GradientLimit())
    T.ngrad[] += 1
    return T.f(x)
end

"""
    warmup(T, x0, minv0, n, rng; budget) -> (h, κ, z, gradients, stats)

Stan's warm-up from `x0` with initial inverse metric `minv0`, scheduled for `n`
transitions, but stopped as soon as it would need more than `budget` gradient
evaluations (initial step-size search included): it ends at whichever comes
first. The transition interrupted by the budget is discarded, and the step size
is then set to its dual-averaging average, as at the end of a full warm-up (the
metric keeps its last update, `minv0` if no metric window was completed).
Returns the adapted Hamiltonian and kernel (fixed from then on), the final
phase point and the gradient evaluations spent (≤ `budget`). `callback(i, g)`, if
given, is called after every transition i with the gradient evaluations g spent so
far (progress meter), and `on_transition(x)` with the position x after it (to keep the
path of the warm-up; x must not be modified).
"""
function warmup(T::Target, x0::Vector{Float64}, minv0::Vector{Float64}, n::Int,
                rng::AbstractRNG; budget::Int = typemax(Int), log_every::Int = 0,
                tag = "NUTS", callback = nothing, on_transition = nothing)
    g0 = T.ngrad[]
    T.limit[] = budget == typemax(Int) ? typemax(Int) : g0 + budget
    t0 = time()
    try
        h = Hamiltonian(DiagEuclideanMetric(copy(minv0)), T)
        integrator = Leapfrog(find_good_stepsize(rng, h, x0))
        κ = HMCKernel(Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn()))
        adaptor = StanHMCAdaptor(MassMatrixAdaptor(h.metric), StepSizeAdaptor(0.8, integrator))
        h, t = sample_init(rng, h, x0)
        stats = NamedTuple[]
        for i in 1:n
            tnew = try
                transition(rng, h, κ, t.z)
            catch e
                e isa GradientLimit || rethrow()
                nothing
            end
            if tnew === nothing                         # budget reached: stop the warm-up
                if adaptor.ssa.state.m > 0              # adapted since the last window reset
                    AdvancedHMC.Adaptation.finalize!(adaptor)
                    h, κ = AdvancedHMC.update(h, adaptor), AdvancedHMC.update(κ, adaptor)
                end
                log_every > 0 && println("[$tag] warm-up stopped by the budget after ",
                                         i - 1, " transitions, ", T.ngrad[] - g0,
                                         " gradients, ε = ", round(κ.τ.integrator.ϵ; sigdigits = 3))
                break
            end
            t = tnew
            s = stat(t)
            h, κ, _ = AdvancedHMC.adapt!(h, κ, adaptor, i, n, t.z, s.acceptance_rate)
            push!(stats, s)
            callback === nothing || callback(i, T.ngrad[] - g0)
            on_transition === nothing || on_transition(t.z.θ)
            log_every > 0 && i % log_every == 0 &&
                progress(tag, "warm-up", i, T.ngrad[] - g0, t0, s)
        end
        return h, κ, t.z, T.ngrad[] - g0, stats
    finally
        T.limit[] = typemax(Int)
    end
end

"""
    run(T, h, κ, z, budget, monitor, rng) -> (draws, grads, stats, seconds, z)

Transitions with the adapted `h`, `κ` from `z` until `budget` gradient
evaluations have been spent. Only the transitions completed within the budget
are kept: `draws[t, :] = monitor(θ)` after transition t, `grads[t]` the
gradient evaluations spent up to its end. `callback(t, g)`, if given, is called
after every kept transition t with the gradient evaluations g spent so far
(progress meter).
"""
function run(T::Target, h, κ, z, budget::Int, monitor, rng::AbstractRNG;
             log_every::Int = 0, tag = "NUTS", callback = nothing)
    g0 = T.ngrad[]
    draws, grads, stats = Vector{Vector{Float64}}(), Int[], NamedTuple[]
    t0 = time()
    while true
        t = transition(rng, h, κ, z)
        T.ngrad[] - g0 > budget && break
        z = t.z
        push!(draws, monitor(z.θ))
        push!(grads, T.ngrad[] - g0)
        push!(stats, stat(t))
        callback === nothing || callback(length(grads), grads[end])
        log_every > 0 && length(grads) % log_every == 0 &&
            progress(tag, "sampling", length(grads), grads[end], t0, last(stats))
    end
    # No transition fits in a very small budget (tests): an empty draws matrix.
    D = isempty(draws) ? zeros(0, length(monitor(z.θ))) : permutedims(reduce(hcat, draws))
    return D, grads, stats, time() - t0, z
end

"""Adapted inverse metric and step size of `(h, κ)`, to store and pass to `rebuild`."""
adapted(h, κ) = (minv = copy(h.metric.M⁻¹), ε = κ.τ.integrator.ϵ)

"""Hamiltonian, kernel and phase point at x with a stored inverse metric and step size."""
function rebuild(T::Target, minv::Vector{Float64}, ε::Float64, x::Vector{Float64},
                 rng::AbstractRNG)
    h = Hamiltonian(DiagEuclideanMetric(copy(minv)), T)
    κ = HMCKernel(Trajectory{MultinomialTS}(Leapfrog(ε), GeneralisedNoUTurn()))
    h, t = sample_init(rng, h, x)
    return h, κ, t.z
end

"""Seconds per gradient evaluation of NUTS transitions from `z` (tree overhead included)."""
function time_per_gradient(T::Target, h, κ, z, budget::Int, rng::AbstractRNG)
    g0 = T.ngrad[]
    seconds = @elapsed while T.ngrad[] - g0 < budget
        z = transition(rng, h, κ, z).z
    end
    return seconds / (T.ngrad[] - g0)
end

function progress(tag, phase, i, grads, t0, s)
    println("[$tag] $phase transition $i, $grads gradients, $(round(Int, time() - t0)) s, ",
            "ε = $(round(s.step_size; sigdigits = 3)), depth $(s.tree_depth)")
    flush(stdout)
end

end # module
