# UTR.jl: Universal Trust-Region Methods

A standalone Julia package for the **Universal Trust-Region (UTR)** method and its
accelerated enhancements, originally hosted at
[DRSOM.jl](https://github.com/bzhangcw/DRSOM.jl).

## Algorithms


| Exported name                               | Method                              |
| ------------------------------------------- | ----------------------------------- |
| `UniversalTrustRegion`                      | Universal Trust-Region (UTR)        |
| `ATR` (`= AcceleratedUniversalTrustRegion`) | Accelerated universal trust-region  |
| `ATRMS` (`= AcceleratedUniversalTrustRegionMonteiroSvaiter`) | Accelerated universal trust-region (Monteiro–Svaiter type) |
| `CubicRegularizationVanilla`                | Vanilla cubic regularization        |
<!-- | `MS` (`= AcceleratedMonteiroSvaiter`)       | Monteiro–Svaiter accelerated Newton | -->


> **Note.** The package/module is named `UTR`, so the universal trust-region
> constructor is exported under its full name `UniversalTrustRegion` (a `UTR`
> binding would clash with the module name).



## Usage

```julia
using Pkg; Pkg.activate("."); Pkg.instantiate()
using UTR, SparseArrays

f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
g(x) = [-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2), 200 * (x[2] - x[1]^2)]
H(x) = sparse([2-400*(x[2]-3x[1]^2) -400*x[1]; -400*x[1] 200.0])

# Compare all three outer strategies with the same shifted Cholesky solver.
for strategy in (:simple, :ne, :adaptive)
    solve = UniversalTrustRegion(; strategy, subpstrategy=:cholesky)
    r = solve(; x0=[-1.2, 1.0], f, g, H, maxiter=200, tol=1e-6, verbose=0)
    @show r.name r.state.x r.state.ϵ r.state.reason
end
```

## UTR strategies

| `strategy` | Result label | Step selection and stopping condition |
| --- | --- | --- |
| `:simple` | UTR-Simple | FO-Chol uses the gradient-scaled shift and radius of Strategy 2.1. Stops when the gradient norm is at most `tol`. |
| `:ne` | UTR-NE | SO-Chol uses shifted positive-definiteness tests to detect negative curvature (Strategy 4.1). Stops when the gradient norm is below `tol` and `H + penalty * sqrt(tol) * I` is positive definite. |
| `:adaptive` | UTR-Adaptive | Original UTR.jl method with ratio-based updates. Stops on a small gradient or radius. |

`UniversalTrustRegion()` keeps the original `:adaptive` behavior and `:UTR` label.
Both `strategy` and `subpstrategy` can be set at construction or overridden at
the solve call. Use `bool_trace=true` to save states in `r.trajectory`. The
initial state counts as iteration 1. Check `r.state.reason` for termination
and `r.state.curvature_certified` for the UTR-NE certificate.

The two migrated strategies implement Algorithm 2 of [Jiang et al., §4–5](https://arxiv.org/pdf/2311.11489v5#page=16),
adapted from [AdaptiveUTR.jl at 6f9027b](https://github.com/Blitz-Jiang/universal-trust-region-experiment/tree/6f9027b1897b7f0a7efea2bc59959f72de20c2d1)
under the MIT license. They test objective decrease and gradient contraction.
Set `convex=true` for the convex gradient bound. Solve keywords include
`rho_initial=1.0`, `rho_minimum=1e-5`, `rho_initializer=:constant` (or `:secant`),
`gamma_increase=2.25`, `gamma_decrease=1.75`, `eta=29/1200`, `xi=0.5`, and
`itermax=20` (maximum penalty increases per outer iteration).
`state.penalty` is the penalty for the next trial. `state.ρ` records the
actual-to-predicted reduction ratio.

### Subproblem solvers

- `:cholesky` selects the shared solver for dense or sparse Hessians. It reuses
  compatible factors and uses a dense spectral fallback for unresolved or
  singular subproblems. The counters are `state.cholesky_factorizations`
  and `state.spectral_fallbacks`.
- `:direct` (default) uses that same solver for UTR-Simple and UTR-NE. It
  preserves the original sparse solver for UTR-Adaptive and uses the shared
  solver for dense Hessians.
- `:lanczos` is available with `:adaptive`, including matrix-free
  `hvp(x, v, out)`. UTR-Simple and UTR-NE can also take this callback in
  place of `H`, but materialize its columns for Cholesky.

### Basic tests

Run from the package root after instantiating the root environment.
The tests use local examples and need no benchmark data or experiment setup.

```bash
julia --project=. test/runtests.jl
```

## Layout

```
src/
  UTR.jl                   # module entry point (include order + aliases)
  utilities/               # autodiff, counters, display, line searches, ...
    subp/                  # trust-region / regularized subproblem solvers
  algorithms/
    interface.jl           # IterativeAlgorithm / Result / oracle counting
    utr.jl                 # UniversalTrustRegion
    utr_strategies.jl      # UTR-Simple and UTR-NE
    atr.jl                 # ATR
    atrms.jl               # ATRMS (Monteiro–Svaiter-type ATR)
  others/
    cubicreg_vanilla.jl    # CubicRegularizationVanilla baseline
test/
  runtests.jl              # lightweight solver tests
  setup.jl                 # sets up the (heavy) experiment environment
  Project.toml             # experiment-only deps
  Manifest.toml            # pinned to upstream DRSOM.jl's resolved environment
  lp.jl, tools.jl          # shared experiment helpers
  third-party/             # vendored AdaptiveRegularization.jl, LIBSVMFileIO.jl
  instances/               # LIBSVM datasets (a4a included)
  test_paper_utr/          # paper experiment scripts for @reference [1]
  test_paper_utr_acc/      # paper experiment scripts for @reference [2]
```



## Running the experiments

The `test/` directory has its own environment that pulls in the heavy
experiment-only dependencies (Optim, Plots, NLPModels, AdaptiveRegularization, …),
plus two vendored packages under `test/third-party/`. Its `Manifest.toml` is the
same resolved environment as upstream DRSOM.jl, so the pinned versions are reused
as-is. Set it up with the setup script:

```bash
julia --project=test test/setup.jl
```

Then run a paper script from the repo root (so relative data paths resolve):

```bash
julia --project=test test/test_paper_utr/test_logistic.jl
julia --project=test test/test_paper_utr_acc/test_logistic_atr_batch.jl   # ATR / MS comparison
```



## License

`UTR.jl` is licensed under the MIT License. See `LICENSE` for details.

## Developers

- Yuntian Jiang [yuntianjiang07@gmail.com](mailto:yuntianjiang07@gmail.com)
- Chuwen Zhang [chuwzhang@gmail.com](mailto:chuwzhang@gmail.com)



## Reference

[1] Jiang, Y., He, C., Zhang, C. et al. Beyond Nonconvexity: A Universal Trust-Region Method with New Analyses. J Sci Comput 106, 28 (2026). [https://doi.org/10.1007/s10915-025-03154-y](https://doi.org/10.1007/s10915-025-03154-y)

[2] Jiang, Y., Zhang, C., Jiang, B., Ye, Y.: Accelerating trust-region methods: an attempt to balance global and local efficiency, http://arxiv.org/abs/2511.00680, (2025)