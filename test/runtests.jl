# Run from the package root with julia --project=. test/runtests.jl
using UTR, Test, LinearAlgebra, SparseArrays

@testset "UniversalTrustRegion" begin
    tol = 1e-6
    options = (; tol, maxiter=100, verbose=0)

    @testset "Sparse quadratic" begin
        A = sparse([4.0 1.0; 1.0 3.0])
        f(x) = dot(x, A * x) / 2
        g(x) = A * x
        H(x) = A
        x0 = [3.0, -2.0]
        problem = (; x0, f, g, H)
        legacy = UniversalTrustRegion()(; problem..., options..., subpstrategy=:direct)
        @test legacy.name == :UTR
        @test isempty(legacy.trajectory)

        for strategy in (:simple, :ne, :adaptive)
            solver = UniversalTrustRegion(; strategy, subpstrategy=:direct)
            result = solver(; problem..., options..., bool_trace=true)
            state = result.state
            @test result isa UTR.Result
            @test norm(g(state.x)) <= tol
            @test state.fx ≈ f(state.x)
            @test state.ϵ <= tol
            @test state.kH > 0
            @test first(result.trajectory).x == [3.0, -2.0]
            @test last(result.trajectory).x == state.x
            @test x0 == [3.0, -2.0]
            if strategy == :adaptive
                @test state.x ≈ legacy.state.x
                @test state.kH == legacy.state.kH
            else
                @test state.ϵ ≈ norm(g(state.x))
                @test state.reason == (strategy == :simple ? :first_order : :second_order)
            end
        end
        @test_throws ArgumentError UniversalTrustRegion(; strategy=:unknown)(; problem..., options...)
    end

    @testset "Dense strict saddle" begin
        f(x) = x[1]^4 / 4 - x[1]^2 / 2 + x[2]^2 / 2
        g(x) = [x[1]^3 - x[1], x[2]]
        H(x) = [3x[1]^2-1 0.0; 0.0 1.0]
        problem = (; x0=zeros(2), f, g, H)
        simple = UniversalTrustRegion(; strategy=:simple)(; problem..., options...)
        @test simple.state.reason == :first_order
        @test simple.state.kH == 0
        @test simple.state.x == zeros(2)

        ne = UniversalTrustRegion()(; strategy=:ne, problem..., options...)
        @test ne.state.reason == :second_order
        @test ne.state.kH > 0
        @test norm(g(ne.state.x)) <= tol
        @test isposdef(H(ne.state.x))
        @test ne.state.fx ≈ -0.25
        @test abs(ne.state.x[1]) ≈ 1.0 atol=tol
    end
end

@testset "Shared shifted Cholesky solver" begin
    f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    g(x) = [-2*(1 - x[1]) - 400*x[1]*(x[2] - x[1]^2), 200*(x[2] - x[1]^2)]
    H(x) = sparse([2-400*(x[2]-3x[1]^2) -400*x[1]; -400*x[1] 200.0])
    for (strategy, label) in ((:simple, "UTR-Simple"), (:ne, "UTR-NE"), (:adaptive, "UTR-Adaptive"))
        solver = UniversalTrustRegion(; strategy, subpstrategy=:cholesky)
        r = solver(; x0=[-1.2, 1.0], f, g, H, maxiter=200, tol=1e-6, verbose=0)
        @test r.name == Symbol(label)
        @test r.state.x ≈ ones(2) atol=1e-5
        @test r.state.ϵ ≈ norm(g(r.state.x))
        @test r.state.ϵ <= 1e-6
        @test r.state.cholesky_factorizations > 0
        @test r.state.curvature_certified == (strategy == :ne)
    end
    @test_throws ArgumentError UniversalTrustRegion(strategy=:ne, subpstrategy=:lanczos)
    @test_throws ArgumentError UniversalTrustRegion(strategy=:simple)(; x0=ones(2), f, g, H, xi=1.0)
end

@testset "Rejected trials and reused gradient storage" begin
    f(x) = x[1] + 41.6*x[1]^4
    buffer = zeros(1)
    g(x) = (buffer[1] = 1 + 166.4*x[1]^3; buffer)
    H(x) = reshape([499.2*x[1]^2], 1, 1)
    solve = UniversalTrustRegion(strategy=:ne, name=:trial)
    args = (; f, g, H, x0=[0.0], convex=true, xi=0.9, maxiter=2, verbose=0, bool_trace=true)
    rejected = solve(; args..., itermax=0)
    @test rejected.state.reason == :inner_loop_failed
    @test rejected.state.x == [0.0]
    @test rejected.state.∇f == [1.0]
    @test only(rejected.trajectory).reason == :inner_loop_failed
    retried = solve(; args...)
    @test retried.name == :trial
    @test retried.state.fx < 0
    @test retried.state.k₂ > 1
    @test retried.state.kH == 1
    @test retried.trajectory[1].∇f == [1.0]
end

@testset "Hessian-vector products" begin
    f(x) = dot(x, x)/2
    g(x) = copy(x)
    hvp(x, v, out) = copyto!(out, v)
    for strategy in (:simple, :ne, :adaptive)
        subpstrategy = strategy == :adaptive ? :lanczos : :direct
        result = UniversalTrustRegion(; strategy, subpstrategy)(;
            x0=[1.0, 2.0], f, g, hvp, maxiter=50, verbose=0)
        @test result.state.ϵ <= 1e-6
        @test result.state.kh > 0
        @test result.state.kH == 0
    end
end

@testset "NE handles curvature orthogonal to the gradient" begin
    f(x) = x[1]^4/4 - x[1]^2/2 + 500*x[2]^2 + x[2]
    g(x) = [x[1]^3 - x[1], 1000*x[2]+1]
    H(x) = spdiagm([3*x[1]^2-1, 1000.0])
    r = UniversalTrustRegion(strategy=:ne)(; x0=zeros(2), f, g, H, maxiter=2, verbose=0)
    @test r.state.strategy_case == :negative_curvature
    @test r.state.spectral_fallbacks == 1
    @test r.state.θ ≈ 1.0
    @test norm(r.state.d) ≈ 0.5
    @test abs(r.state.d[1]) > 0.49
    @test !r.state.curvature_certified
end

@testset "NE certifies a stationary start" begin
    f(x) = dot(x, x)/2
    g(x) = copy(x)
    H(x) = Matrix{Float64}(I, 2, 2)
    r = UniversalTrustRegion(strategy=:ne)(; x0=zeros(2), f, g, H, verbose=0, bool_trace=true)
    @test r.state.reason == :second_order
    @test only(r.trajectory).curvature_certified
    @test r.state.kH == 1
    @test r.state.k₂ == 0
end
