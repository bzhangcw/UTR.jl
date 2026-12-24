# Adapted from Blitz-Jiang/universal-trust-region-experiment, commit 6f9027b.
# Copyright (c) 2026 Yuntian Jiang, Chuwen Zhang. MIT license (see LICENSE).

"""Shifted factorizations, curvature bounds and warm starts for one Hessian model.

Only the current strategy's threshold factor is retained; every other shift
reuses sparse symbolic analysis. Numerical factors and bounds are invalidated
when the outer model changes, including when a callback reuses a matrix object.
"""
mutable struct CholeskyWorkspace
    matrix::Any
    factor::Any
    factor_shift::Float64
    factor_success::Bool
    retained_factors::Dict{Float64,Any}
    colptr::Vector{Int}
    rowval::Vector{Int}
    dense_buffer::Matrix{Float64}
    warm_multiplier::Float64
    numeric_factorizations::Int
    symbolic_factorizations::Int
    positive_shift::Float64
    nonpositive_shift::Float64
    spectral::Any
end

CholeskyWorkspace() = CholeskyWorkspace(
    nothing, nothing, NaN, false, Dict{Float64,Any}(), Int[], Int[],
    zeros(0, 0), 0.0, 0, 0, Inf, -Inf, nothing,
)

# Call once per outer iterate, even when the Hessian callback reuses storage.
function prepare_cholesky!(workspace::CholeskyWorkspace, hessian)
    hessian === nothing && throw(ArgumentError("Cholesky requires an explicit Hessian"))
    matrix = hessian isa Symmetric || hessian isa Hermitian ? parent(hessian) : hessian
    if matrix isa SparseMatrixCSC
        matrix = SparseMatrixCSC{Float64,Int}(sparse(hessian))
        same_pattern = workspace.matrix isa SparseMatrixCSC &&
                       workspace.colptr == matrix.colptr && workspace.rowval == matrix.rowval
        same_pattern || (workspace.factor = nothing)
        workspace.colptr = copy(matrix.colptr)
        workspace.rowval = copy(matrix.rowval)
    else
        matrix = Matrix{Float64}(hessian)
        workspace.factor = nothing
        size(workspace.dense_buffer) == size(matrix) ||
            (workspace.dense_buffer = similar(matrix))
        empty!(workspace.colptr)
        empty!(workspace.rowval)
    end
    size(matrix, 1) == size(matrix, 2) || throw(DimensionMismatch("the Hessian must be square"))
    issymmetric(matrix) || throw(ArgumentError("the Hessian must be symmetric"))
    all(isfinite, matrix isa SparseMatrixCSC ? nonzeros(matrix) : matrix) ||
        throw(ArgumentError("the Hessian must be finite"))
    workspace.matrix = matrix
    workspace.factor_shift = NaN
    workspace.factor_success = false
    empty!(workspace.retained_factors)
    workspace.positive_shift = Inf
    workspace.nonpositive_shift = -Inf
    workspace.spectral = nothing
    return workspace
end

function _factor_cholesky!(workspace::CholeskyWorkspace, total_shift; retain=false)
    isfinite(total_shift) || throw(ArgumentError("the diagonal shift must be finite"))
    factor = get(workspace.retained_factors, total_shift, nothing)
    factor !== nothing && return factor
    if total_shift == workspace.factor_shift
        factor = workspace.factor_success ? workspace.factor : nothing
    else
        workspace.numeric_factorizations += 1
        matrix = workspace.matrix
        factor = try
            if matrix isa SparseMatrixCSC
                if workspace.factor === nothing
                    workspace.symbolic_factorizations += 1
                    workspace.factor = cholesky(Symmetric(matrix); shift=total_shift, check=false)
                else
                    cholesky!(workspace.factor, Symmetric(matrix); shift=total_shift, check=false)
                end
                workspace.factor
            else
                copyto!(workspace.dense_buffer, matrix)
                for index in axes(matrix, 1)
                    workspace.dense_buffer[index, index] += total_shift
                end
                workspace.factor = cholesky!(Hermitian(workspace.dense_buffer); check=false)
            end
        catch error
            # Illegal arguments, allocation failures and nonfinite inputs are not
            # evidence of nonpositive curvature; only actual PD failure is.
            error isa PosDefException || rethrow()
            nothing
        end
        workspace.factor_shift = total_shift
        workspace.factor_success = factor !== nothing && issuccess(factor)
        if workspace.factor_success
            workspace.positive_shift = min(workspace.positive_shift, total_shift)
        else
            workspace.nonpositive_shift = max(workspace.nonpositive_shift, total_shift)
        end
        factor = workspace.factor_success ? factor : nothing
    end
    if retain && factor !== nothing
        # A later numeric refactorization overwrites the live factor. Preserve
        # the strategy factor so the regularized subproblem can reuse it.
        workspace.retained_factors[Float64(total_shift)] = copy(factor)
        return workspace.retained_factors[Float64(total_shift)]
    end
    return factor
end

function _positive_definite!(workspace, total_shift; retain=false)
    total_shift >= workspace.positive_shift && return true
    total_shift <= workspace.nonpositive_shift && return false
    return _factor_cholesky!(workspace, total_shift; retain) !== nothing
end

function _refined_cholesky_direction(factor, matrix, gradient, total_shift, tolerance)
    direction = Vector{Float64}(factor \ (-gradient))
    for _ in 1:3
        hessian_step = matrix * direction
        residual = gradient + hessian_step + total_shift * direction
        scale = max(norm(gradient), norm(hessian_step), abs(total_shift) * norm(direction), eps(Float64))
        norm(residual) <= tolerance * scale && break
        direction -= factor \ residual
    end
    return direction
end

function _cholesky_step_valid(matrix, gradient, direction, shift, radius, multiplier, options)
    all(isfinite, direction) && isfinite(multiplier) && multiplier >= 0 || return false
    hessian_step = matrix * direction
    all(isfinite, hessian_step) || return false
    step_norm = norm(direction)
    isfinite(step_norm) || return false
    stationarity = norm(gradient + hessian_step + (shift + multiplier) * direction)
    scale = max(norm(gradient), norm(hessian_step),
                abs(shift + multiplier) * step_norm, eps(Float64))
    complementarity_scale = max(norm(gradient), multiplier * step_norm, eps(Float64))
    isfinite(stationarity) && isfinite(scale) && isfinite(complementarity_scale) || return false
    return stationarity <= options.subproblem_tolerance * scale &&
           step_norm <= radius * (1 + options.trust_region_tolerance) &&
           abs(multiplier * (step_norm - radius)) <=
               options.subproblem_tolerance * complementarity_scale
end

function _cholesky_result(workspace, gradient, direction, shift, multiplier,
                          iterations, fallbacks, converged)
    hessian_step = workspace.matrix * direction
    predicted_decrease = -dot(gradient, direction) - dot(direction, hessian_step) / 2 -
                         shift * dot(direction, direction) / 2
    converged && (workspace.warm_multiplier = multiplier)
    return (; step=direction, multiplier, iterations, predicted_decrease, converged,
            spectral_fallbacks=fallbacks)
end

function _cholesky_spectral_fallback!(workspace, gradient, shift, radius, options,
                                       iterations)
    if workspace.spectral === nothing
        # A singular hard case needs a null/negative-curvature direction; a
        # small shifted-system residual alone is insufficient. This private
        # safeguard is not a separate solver mode.
        workspace.spectral = eigen(Symmetric(Matrix(workspace.matrix)))
    end
    spectral = workspace.spectral
    step, multiplier, secular_iterations = solve_trust_region_spectral(
        spectral.values, spectral.vectors, gradient, shift, radius, options,
    )
    converged = trust_region_kkt_satisfied(
        vector -> workspace.matrix * vector, gradient, step, shift,
        radius, multiplier, minimum(spectral.values), options,
    )
    return _cholesky_result(workspace, gradient, step, shift, multiplier,
        iterations + secular_iterations, 1, converged)
end

"""Solve a regularized trust-region model by shifted Cholesky and a secular search.

The actual matrix is H + (shift + multiplier)I. The multiplier is
never reset to zero merely because the unshifted residual is small. Successful
normal steps retain a positive-definite Cholesky certificate for that matrix.
Hard/ill-conditioned cases fall back to a separately counted full spectrum.
"""
function solve_cholesky_subproblem!(
    workspace::CholeskyWorkspace,
    gradient,
    shift, radius,
    options,
)
    matrix = workspace.matrix
    length(gradient) == size(matrix, 1) || throw(DimensionMismatch("gradient/Hessian mismatch"))
    all(isfinite, gradient) || throw(ArgumentError("the gradient must be finite"))
    isfinite(shift) && shift >= 0 || throw(ArgumentError("the regularization must be nonnegative"))
    isfinite(radius) && radius > 0 || throw(ArgumentError("the trust-region radius must be positive"))
    if workspace.spectral !== nothing
        return _cholesky_spectral_fallback!(workspace, gradient, shift, radius, options, 0)
    end

    # An interior solution is valid only after factorizing the unshifted model.
    # In particular a small residual with an indefinite matrix is insufficient.
    factor = shift <= workspace.nonpositive_shift ? nothing : _factor_cholesky!(workspace, shift)
    if factor !== nothing
        direction = _refined_cholesky_direction(factor, matrix, gradient, shift, options.subproblem_tolerance)
        if _cholesky_step_valid(matrix, gradient, direction, shift, radius, 0.0, options)
            return _cholesky_result(workspace, gradient, direction, shift, 0.0,
                1, 0, true)
        end
    end

    # At zero gradient, a non-PD model is the exact singular hard case.
    # There is no secular root with a nonzero right-hand side to search for.
    iszero(norm(gradient)) && return _cholesky_spectral_fallback!(
        workspace, gradient, shift, radius, options, 1)

    lower = max(0.0, workspace.nonpositive_shift - shift)
    upper = max(nextfloat(lower), 2lower, workspace.warm_multiplier, norm(gradient) / radius,
                sqrt(eps(Float64)) * max(opnorm(matrix, Inf), abs(shift), eps(Float64)))
    upper_direction = zeros(Float64, length(gradient))
    upper_factor = nothing
    iterations = 1
    # Find a positive-definite, feasible upper endpoint. An unsuccessful
    # Cholesky or a step outside the ball gives a safe lower multiplier bound.
    while iterations < options.max_cholesky_iterations
        iterations += 1
        isfinite(upper) && isfinite(shift + upper) || break
        factor = _factor_cholesky!(workspace, shift + upper)
        if factor !== nothing
            direction = _refined_cholesky_direction(factor, matrix, gradient, shift + upper, options.subproblem_tolerance)
            all(isfinite, direction) || return _cholesky_spectral_fallback!(
                workspace, gradient, shift, radius, options, iterations)
            if norm(direction) <= radius
                upper_direction, upper_factor = direction, factor
                break
            end
        end
        lower = upper
        upper *= 2
    end

    current_multiplier = upper
    current_direction = upper_direction
    current_factor = upper_factor
    while upper_factor !== nothing && iterations <= options.max_cholesky_iterations
        if current_factor !== nothing &&
           _cholesky_step_valid(matrix, gradient, current_direction, shift, radius, current_multiplier, options)
            return _cholesky_result(workspace, gradient, current_direction, shift, current_multiplier,
                iterations, 0, true)
        end
        iterations >= options.max_cholesky_iterations && break
        width = upper - lower
        width <= 64 * eps(Float64) * max(abs(lower), abs(upper), abs(shift), eps(Float64)) && break

        # Newton on 1/||d(lambda)|| - 1/radius uses the last factor even if
        # that point lies outside the ball. Bracketing guards every proposal.
        # A failed factorization simply falls back to a bisection proposal.
        proposal = lower + width / 2
        if current_factor !== nothing
            step_norm = norm(current_direction)
            # One triangular solve gives d'A^-1d, including CHOLMOD's
            # permutation; applying the full inverse would need two solves.
            rhs = matrix isa SparseMatrixCSC ? current_direction[current_factor.p] : current_direction
            denominator = sum(abs2, current_factor.L \ rhs)
            correction = (step_norm - radius) * step_norm^2 / (radius * denominator)
            newton = current_multiplier + correction
            if isfinite(newton) && lower < newton < upper
                proposal = newton
            end
        end
        (proposal == lower || proposal == upper) && break
        iterations += 1
        factor = _factor_cholesky!(workspace, shift + proposal)
        current_multiplier = proposal
        current_factor = factor
        if factor === nothing
            lower = proposal
            continue
        end
        direction = _refined_cholesky_direction(factor, matrix, gradient, shift + proposal, options.subproblem_tolerance)
        current_direction = direction
        all(isfinite, direction) || return _cholesky_spectral_fallback!(
            workspace, gradient, shift, radius, options, iterations)
        if norm(direction) <= radius
            upper, upper_direction = proposal, direction
        else
            lower = proposal
        end
    end
    return _cholesky_spectral_fallback!(workspace, gradient, shift, radius, options,
        iterations)
end
