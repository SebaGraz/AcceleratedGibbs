# Preamble of every script: activates the environment of the repository (Project.toml at
# its root, which also makes `using AcceleratedGibbs` load the samplers of `src/`) and
# defines its folders. A script can therefore be run from anywhere, as
# `julia <folder>/<script>.jl`.

using Pkg
const ROOT = normpath(joinpath(@__DIR__, ".."))
abspath(Base.active_project()) == joinpath(ROOT, "Project.toml") || Pkg.activate(ROOT; io = devnull)

const DATA_DIR = joinpath(ROOT, "data")
const RESULTS_ROOT = joinpath(ROOT, "results")
haskey(ENV, "GKSwstype") || (ENV["GKSwstype"] = "100")      # Plots/GR without a display

"""Folder `results/<name>` (created) for the result files of a script."""
results_dir(name) = mkpath(joinpath(RESULTS_ROOT, name))

"""Value of the option `--name=value` of the command line, or `default`."""
function option(name, default)
    for a in ARGS
        a == "--$name" && return "true"
        startswith(a, "--$name=") && return String(split(a, "="; limit = 2)[2])
    end
    return default
end
