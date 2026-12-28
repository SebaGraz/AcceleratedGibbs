# Common part of the scripts on Gaussian targets: environment, samplers, test targets,
# diagnostics and plot helpers.

include(joinpath(@__DIR__, "setup.jl"))

using Random, LinearAlgebra, Statistics, Printf
using CSV, DataFrames, LaTeXStrings, Plots
using AcceleratedGibbs

include(joinpath(@__DIR__, "diagnostics.jl"))
include(joinpath(@__DIR__, "gaussian_targets.jl"))
include(joinpath(@__DIR__, "plotting.jl"))
