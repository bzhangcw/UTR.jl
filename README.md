# UTR.jl

UTR.jl implements universal trust-region methods [[1]](#ref-1) and their accelerated variants [[2]](#ref-2) in Julia.
We migrated the original solvers from [DRSOM.jl](https://github.com/bzhangcw/DRSOM.jl)
and the FO-Chol and SO-Chol solvers from [Yuntian Jiang’s AdaptiveUTR.jl](https://github.com/Blitz-Jiang/universal-trust-region-experiment).

## Variants

| Variant | Method | Julia interface | Paper |
| --- | --- | --- | --- |
| UTR-Simple | Simple Strategy (with gradient-based stopping) | `UniversalTrustRegion(strategy=:simple)` | [[1]](#ref-1) |
| UTR-NE | Strategy 4.1 with negative curvature detection | `UniversalTrustRegion(strategy=:ne)` | [[1]](#ref-1) |
| UTR-Adaptive | Original UTR with ratio-based updates | `UniversalTrustRegion(strategy=:adaptive)` | [[1]](#ref-1) |
| ATR | Accelerated trust region with local detection | `ATR()` with `subpstrategy=:nesterov` at solve time | [[2]](#ref-2), Alg. 1 |
| ATR-MS | Accelerated trust-region extragradient | `ATRMS()` | [[2]](#ref-2), Alg. 2 |

`UniversalTrustRegion()` defaults to UTR-Adaptive. The package also includes
cubic regularization (`CRM`), its accelerated variant, and Monteiro–Svaiter accelerated Newton (`MS`).

## Quick start

Run Julia from the package root. This example compares the three UTR variants
on the Rosenbrock function using the same Cholesky solver.

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()

using UTR, SparseArrays

f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
g(x) = [-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2), 200 * (x[2] - x[1]^2)]
H(x) = sparse([2-400*(x[2]-3x[1]^2) -400*x[1]; -400*x[1] 200.0])

for strategy in (:simple, :ne, :adaptive)
    solve = UniversalTrustRegion(; strategy, subpstrategy=:cholesky)
    r = solve(; x0=[-1.2, 1.0], f, g, H, maxiter=200, tol=1e-6, verbose=0)
    @show r.name r.state.x r.state.ϵ r.state.reason
end
```

UTR-Adaptive also supports matrix-free Hessian-vector products with `subpstrategy=:lanczos`.

## Tests and experiments

Run the basic tests from the package root.

```bash
julia --project=. test/runtests.jl
```

The paper experiments use a separate Julia environment.

```bash
julia --project=test test/setup.jl
julia --project=test test/test_paper_utr/test_logistic.jl                # [1]
julia --project=test test/test_paper_utr_acc/test_logistic_atr_batch.jl  # [2]
```

## References

<a id="ref-1"></a>
[1] Yuntian Jiang, Chang He, Chuwen Zhang, Dongdong Ge, Bo Jiang, and Yinyu Ye.
[Beyond Nonconvexity: A Universal Trust-Region Method with New Analyses](https://arxiv.org/abs/2311.11489).
[*Journal of Scientific Computing* **106**, 28 (2026)](https://doi.org/10.1007/s10915-025-03154-y).

<a id="ref-2"></a>
[2] Yuntian Jiang, Chuwen Zhang, Bo Jiang, and Yinyu Ye.
[Accelerating Trust-Region Methods: An Attempt to Balance Global and Local Efficiency](https://arxiv.org/abs/2511.00680).
arXiv:2511.00680 (2025).

## Developers

- [Yuntian Jiang](mailto:yuntianjiang07@gmail.com)
- [Chuwen Zhang](mailto:chuwzhang@gmail.com)

## License

[MIT](LICENSE)
