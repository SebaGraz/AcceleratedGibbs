# AcceleratedGibbs

Julia code for the paper

> **Accelerated Gibbs: a dimension-free ballistic sampler for conditionally-conjugate models**
> S. Grazzi, A. Pandolfi, G. Zanella.

Accelerated Gibbs (AG) is a coordinate-wise sampler that, like the Gibbs sampler, only uses the
full conditional distributions of the target, and adds to each coordinate a velocity with
friction. This repository contains the samplers and every script needed to reproduce the
figures and tables of the paper.

- [Installation](#installation)
- [Layout](#layout)
- [The samplers](#the-samplers)
- [Reproducing the paper](#reproducing-the-paper): one command per figure or table
- [Gaussian targets](#gaussian-targets-closed-form-no-simulation), [truncated Gaussians](#truncated-gaussians), [simulated matrix factorization](#matrix-factorization-on-simulated-data)
- [Applications with real data](#applications-with-real-data): crossed effects, probit, MovieLens
- [Data](#data)

## Installation

The code was run with Julia 1.13 (it needs 1.10 or later). From the root of the repository:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'    # installs the packages of Manifest.toml
julia --project=. test/runtests.jl                      # optional: tests, about one minute
```

`Manifest.toml` pins the package versions used for the paper. With another version of Julia,
run `julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'` instead (other
package versions may change the last digits of some results and the margins of the figures).

Every script activates this environment by itself, so it can be run from any folder as
`julia <folder>/<script>.jl`; `-t 8` gives Julia 8 threads (the long scripts use them to run
chains in parallel).

All outputs (CSV files, figures as PDF and PNG, LaTeX tables) are written to
`results/<folder>/`, which is not under version control.

## Layout

```
src/                              the samplers (package AcceleratedGibbs)
  coordinate_updates.jl             update of one coordinate; Gaussianizing maps of Gaussian,
                                    Gamma and truncated-normal full conditionals
  gaussian_samplers.jl              GS, DS-GS, AG, DS-AG, RS-AG on a Gaussian target
  autoregressive.jl                 their autoregressive matrices, spectral radii, relaxation times
  truncated_gaussian.jl             GS and AG on a Gaussian truncated to the positive orthant
illustration/                     Figure 1
gaussian_targets/                 Figures 2, 3, 4 and 7 (closed-form relaxation times, paths)
truncated_gaussians/              Figure 5 (left) and Figure 8
matrix_factorization_simulated/   Figure 5 (right) and Figure 9
crossed_effects/                  crossed random effects model on InstEval      ┐
probit/                           probit model on the voter data                ├ Table 1, Tables 2–6, Figure 6
matrix_factorization_movielens/   matrix factorization of MovieLens 32M         ┘
applications_summary/             the tables and the trace figure of the three applications
utils/                            diagnostics (R̂, ESS), NUTS baseline, driver of the applications, plot style
data/                             InstEval and voter data (MovieLens is downloaded, see Data)
test/                             tests
```

Each application folder has a `model.jl` (the model: full conditionals, one sweep of GS and
AG, log posterior and gradient for NUTS) and a `run.jl` (the experiment). The header of every
script describes the experiment, its options and its output files.

## The samplers

| constructor   | in the paper | one sweep |
|:--------------|:-------------|:----------|
| `GS()`        | GS           | Gibbs sampler, forward–backward scan `1, …, d-1, d, d-1, …, 1` |
| `DSGS()`      | deterministic-scan GS | Gibbs sampler, scan `1, …, d` |
| `AG(h, γ)`    | AG           | forward–backward scan: coordinates `1, …, d-1` for a time `h/2`, `d` for `h`, then `d-1, …, 1` for `h/2` |
| `DSAG(h, γ)`  | DS-AG        | scan `1, …, d`, each coordinate for a time `h` |
| `RSAG(h, γ)`  | RS-AG        | `d` coordinates drawn uniformly at random, each for a time `h` |

`h` is the step size and `γ` the friction. The update of one coordinate of AG maps the
coordinate to a standard Gaussian through its full conditional (`Φ⁻¹ ∘ F`), moves it with its
velocity by the exact solution of the underdamped Langevin dynamics for a time `h`, and maps
it back (`src/coordinate_updates.jl`).

```julia
using AcceleratedGibbs, LinearAlgebra, Random, Statistics

rng = Xoshiro(1)
d = 50
Q = Matrix(SymTridiagonal(fill(2.0, d), fill(-0.999, d - 1)))    # target N(0, Q⁻¹)

# tuning of the paper for Gaussian targets: m and ℓ are the extreme eigenvalues of Q rescaled to unit diagonal
m, ℓ = extrema(eigvals(Symmetric(jacobi_normalize(Q))))
ag = AG(5 / sqrt(ℓ), 2 * sqrt(m))                                # AG(h, γ)

chain = GaussianChain(ag, Q, zeros(d); rng)
X = sample!(chain, 100_000; rng)                                 # 10⁵ × d: the positions after each sweep

relaxation_time(ag, Q), relaxation_time(GS(), Q)                 # in sweeps, in closed form: 9.6 and 87.2
```

`TruncatedGaussianChain(sampler, Q, x)` is the same for N(0, Q⁻¹) truncated to the positive
orthant, and `gauss_update`, `gamma_update`, `tn_gaussianize`, `tn_degaussianize` are the
building blocks used by the models of the applications.

## Reproducing the paper

Figure and table numbers are those of the current version of the paper (Figures 7–9 and
Tables 2–6 are in the supplementary material). Times are for a laptop with 8 cores unless
stated otherwise.

| Paper | Command | Time | Output in `results/` |
|:------|:--------|:-----|:---------------------|
| Fig. 1 (traces of GS and AG) | `julia illustration/illustration.jl` | seconds | `illustration/illustration_2d_and_case2.pdf` |
| Fig. 2 (T_rel against κ) | `julia gaussian_targets/relaxation_time_vs_kappa.jl` | seconds | `gaussian_targets/scaling_rho_condition_number.pdf` |
| Fig. 3 (sensitivity to h and γ) | `julia -t 8 gaussian_targets/sensitivity_h_and_gamma.jl` | 1 min | `gaussian_targets/sensitivity_h_and_gamma.pdf` |
| Fig. 4 (paths of DS-AG, RS-AG, AG) | `julia gaussian_targets/scan_orders_paths.jl` | seconds | `gaussian_targets/scan_orders_3d_{DS,RS,AG}.pdf` |
| Fig. 7 (T_rel of the three scans) | `julia gaussian_targets/scan_orders_relaxation_time.jl` | seconds | `gaussian_targets/scan_orders_trel.pdf` |
| Fig. 5 left, Fig. 8 (truncated Gaussians) | `julia -t 8 truncated_gaussians/truncated_gaussians.jl` | 1.7 h | `truncated_gaussians/sim_highlight_truncated.pdf`, `truncated_orthant_ess.pdf` |
| Fig. 5 right, Fig. 9 (simulated matrix factorization) | `julia -t 8 matrix_factorization_simulated/run.jl` | 13 h | `matrix_factorization_simulated/sim_highlight_mf.pdf`, `mf_sim_iact.pdf` |
| Crossed effects | `julia -t 8 crossed_effects/run.jl` | 2 h | `crossed/` (chains and summaries) |
| Probit | `julia -t 25 probit/run.jl` | 1.5 days on 25 cores | `probit/` |
| MovieLens | `julia -t 25 matrix_factorization_movielens/run.jl` | 2.5 days on 25 cores | `movielens/` |
| Table 1, Tables 2–6 | `julia applications_summary/tables.jl` (after the three applications) | seconds | `applications_summary/*.tex`, `summary.txt` |
| Fig. 6 (trace plots) | `julia -t 8 applications_summary/traces.jl` | 30 min | `traces/applications_traces.pdf` |

Every script that takes more than a few seconds stores its numbers in CSV files and can
redraw its figure from them with the argument `plot` (e.g.
`julia truncated_gaussians/truncated_gaussians.jl plot`). 


All runs are seeded, and a chain depends only on its own seed, not on the number of threads
or on the other chains: the same command gives the same numbers.

### Gaussian targets (closed form, no simulation)

On a Gaussian target one sweep of each sampler is a linear autoregression (for RS-AG, in
mean), so that the relaxation time `T_rel = 1/(1 − ρ)` follows from the spectral radius `ρ`
of a matrix (`src/autoregressive.jl`). The targets are N(0, Q⁻¹) with unit-diagonal `Q`,
random eigenvectors and three eigenvalue profiles (one small eigenvalue, `d−1` small
eigenvalues, equally spaced), defined in `utils/gaussian_targets.jl`.

- `relaxation_time_vs_kappa.jl`: GS and AG (`γ = 2√m`, `h = 5/√ℓ`), `d = 100`, condition
  number up to 4⁷, 10 random rotations per point.
- `sensitivity_h_and_gamma.jl`: `T_rel` as a function of `h` and of `γ`, `d = 100`, `κ = 10⁴`.
- `scan_orders_relaxation_time.jl`: AG, DS-AG and RS-AG, `d = 20`.
- `scan_orders_paths.jl`: sample paths of the three scans on a three-dimensional target.

### Truncated Gaussians

`truncated_gaussians/truncated_gaussians.jl`: GS and AG on N(0, Q̄⁻¹) truncated to the
positive orthant, `d = 48`, three eigenvalue profiles, condition numbers 4, …, 4⁸; 8
repetitions of 5 chains per target, convergence time `î_1.01` and integrated autocorrelation
times. `--kappas=4,16,64,256` runs the first condition numbers only (under a minute).

### Matrix factorization on simulated data

`matrix_factorization_simulated/run.jl`: GS and AG (`h = π`, `γ = κ̂^{-1/2}`) on a rank-one
matrix factorization with `G` users and `G` items, `G` from 100 to 10⁴, in two regimes for
the number of observed entries. `--sizes=100,200,500,1000,2000` takes about 25 minutes;
`--deadline=HH:MM` stops a run at a given time.

`κ̂` is the largest integrated autocorrelation time of GS on each dataset. By default the
script uses the values with which the figure of the paper was made
(`matrix_factorization_simulated/kappa_hat_paper.csv`); with `--kappa-hat=gs` it estimates
them from its own GS runs.

## Applications with real data

The three `run.jl` scripts share one driver, `utils/applications.jl`, whose header documents
the protocol, the options and the output files in full. In short:

- **Samplers**: GS; AG with `h = π` and `γ ∈ {0.1, 0.01, 0.001}`; NUTS (AdvancedHMC.jl: diagonal
  mass matrix, maximum depth 10, Stan's warm-up of 1000 transitions, target acceptance 0.8).
- **Chains**: 5 per sampler, all started at the same 5 initial states. One iteration is one
  sweep of GS or AG and one gradient evaluation of NUTS; the warm-up of NUTS is not counted.
- **Burn-in**: the first `N/3` iterations.
- **Convergence time** `î_1.01`: the first `n` at which the rank-normalised split `R̂` of the
  draws with iteration in `(n/2, n]` is below 1.01 for every monitored quantity. A sampler with
  `î_1.01 > N/3` has not converged and gets no ESS.
- **ESS**: overlapping batch means of the rank-normalised draws after the burn-in, per 10³
  iterations and per second.
- **Time per iteration**: measured apart, on one core.

| | `crossed_effects` | `probit` | `matrix_factorization_movielens` |
|:--|:--|:--|:--|
| data | InstEval, n = 73,421 | voter turnout, n = 79,148 | MovieLens 32M, n = 32,000,204 |
| parameters | 4,131 | 796 (plus n latent variables for GS and AG) | 1,712,285 |
| N for GS | 10⁶ | 8·10⁶ | 4.5·10⁴ |
| N for AG | 10⁶ | 10⁶ | 4.5·10⁴ |
| N for NUTS | 10⁶ | 10⁶ | 1.5·10⁵ |
| AG in Table 1 | γ = 0.01 | γ = 0.01 | γ = 0.1 |
| one chain, one core | 30 min | GS 32 h, AG 7 h, NUTS 2 h | GS and AG 16 h, NUTS 46 h |
| disk | 1.8 GB | 80 GB | 0.1 GB |

Each run goes through four stages, in this order: `chains` (GS and AG), `nuts`, `cost`
(time per iteration) and `summary` (R̂, `î_1.01`, ESS). By default all four are run:

```sh
julia -t 8 crossed_effects/run.jl
```

Useful options (the same for the three applications):

```sh
julia -t 8 crossed_effects/run.jl --sweeps=20000                 # a short run of everything
julia -t 25 probit/run.jl --stage=chains --samplers=AG --gammas=0.01   # one sampler, one stage
julia -t 25 probit/run.jl --sweeps-gs=4e6 --thin-gs=2            # another length and storage for GS
julia -t 1 probit/run.jl --stage=cost                            # time per iteration, alone on one core
julia -t 8 probit/run.jl --stage=summary                         # recompute the summaries from the chains on disk
julia -t 8 matrix_factorization_movielens/run.jl --frac=0.01 --sweeps=300   # a test on 1% of the movies
```

Notes on the long runs:

- **Cores.** The stages `chains` and `nuts` run one chain per thread: with `-t 25` the 20
  chains of GS and AG run together, then the 5 of NUTS. With fewer threads the chains queue.
  A progress report is printed every minute (`--progress=60`).
- **Background.** On a server, `nohup julia -t 25 probit/run.jl > probit.log 2>&1 &` keeps
  the run alive after logout. Chains are written when complete, and a relaunch runs only the
  missing ones.
- **Probit, storage.** A chain of 796 monitored quantities over 10⁶ sweeps takes 3.2 GB in
  single precision, the default for this application. The GS chains (8·10⁶ sweeps) are
  stored every 4th sweep, 6.4 GB each. AG chains are always stored at every sweep: with
  `h = π` consecutive sweeps are negatively correlated, and thinning would change their ESS.
  The free space is checked before the chains start.
- **Timing.** For the times of the paper the stage `cost` was run on its own
  (`--stage=cost` with `-t 1`) on the same machine as the chains.
- **MovieLens, NUTS.** The warm-up alone takes about 3.4·10⁵ gradient evaluations (32 hours).

Then the tables and the trace figure:

```sh
julia applications_summary/tables.jl        # Table 1 (applications.tex) and Tables 2–6
julia -t 8 applications_summary/traces.jl   # Figure 6: runs three short pairs of chains, then draws
```

`tables.jl` reads `results/{crossed,probit,movielens}`; `--select=crossed:0.01,probit:0.01,movielens:0.1`
chooses the friction of the AG shown in Table 1, and `--crossed=<folder>` (etc.) reads an
application from another folder.

### Output files of an application

In `results/<application>/`:

| file | content |
|:-----|:--------|
| `convergence.csv` | per sampler: `î_1.01`, N, burn-in, whether it has converged |
| `ess.csv` | per sampler and monitored quantity: ESS per 10³ iterations, R̂, mean, sd |
| `cost.csv` | seconds per 10³ iterations |
| `nuts_chains.csv` | per NUTS chain: warm-up, step size, tree sizes |
| `problem.csv` | size of the problem |
| `raw/<sampler>_chainNN.bin` | the chain: monitored quantities (names in `raw/names.txt`), one row per stored iteration |
| `raw/<sampler>_chainNN.csv` | its settings, seed and wall-clock time |

A chain file is raw little-endian binary: two `Int64` (rows `n`, columns `k`), then the `n × k`
entries column by column, as `Float64` or (probit) `Float32`. For GS and AG row 1 is the
initial state; for NUTS there is one row per transition. In Julia:

```julia
X = open("results/crossed/raw/AG-0.01_chain01.bin") do io
    n, k = read(io, Int64), read(io, Int64)
    read!(io, Matrix{Float64}(undef, n, k))
end
```

## Data

- `data/insteval.csv`: University Lecture/Instructor Evaluations by Students at ETH Zürich,
  from the R package lme4 (Bates et al., 2015).
- `data/dat_cps_2004.csv`: survey data on the 2004 US presidential election (Ghitza and
  Gelman, 2013).
- **MovieLens 32M** (Harper and Konstan, 2015) is not included (239 MB zipped). Download
  `ml-32m.zip` from <https://grouplens.org/datasets/movielens/32m/> and unzip it into
  `data/MovieLens/`, so that `data/MovieLens/ml-32m/ratings.csv` exists:

  ```sh
  mkdir -p data/MovieLens && cd data/MovieLens
  curl -LO https://files.grouplens.org/datasets/movielens/ml-32m.zip
  unzip ml-32m.zip
  ```

  The first run reads the CSV (a few minutes) and keeps a binary copy next to it.
