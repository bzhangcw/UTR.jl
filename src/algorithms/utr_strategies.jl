# Algorithm 2 of Jiang et al., arXiv:2311.11489v5. Adapted from the MIT-licensed
# Blitz-Jiang/universal-trust-region-experiment (6f9027b) for UTRIteration.
# Copyright (c) 2026 Yuntian Jiang, Chuwen Zhang.

function utr_name(strategy)
    isnothing(strategy) && return :UTR
    strategy == :simple && return Symbol("UTR-Simple")
    strategy == :ne && return Symbol("UTR-NE")
    return Symbol("UTR-Adaptive")
end

function validate_utr_strategy(strategy, subpstrategy)
    strategy in (:simple, :ne, :adaptive) ||
        throw(ArgumentError("strategy must be :simple, :ne, or :adaptive"))
    subpstrategy in (:direct, :cholesky, :lanczos) ||
        throw(ArgumentError("subpstrategy must be :direct, :cholesky, or :lanczos"))
    if strategy != :adaptive && subpstrategy == :lanczos
        throw(ArgumentError("strategy=:$strategy requires shifted Cholesky. Use :direct or :cholesky."))
    end
end

function validate_utr_options(iter)
    isnothing(iter.H) && isnothing(iter.hvp) &&
        throw(ArgumentError("provide a Hessian H or a Hessian-vector product hvp"))
    iter.max_cholesky_iterations > 0 || throw(ArgumentError("max_cholesky_iterations must be positive"))
    for key in (:subproblem_tolerance, :trust_region_tolerance)
        value = getfield(iter, key)
        isfinite(value) && value > 0 || throw(ArgumentError("$key must be finite and positive"))
    end
    iter.strategy == :adaptive && return
    iter.mainstrategy == :utr && iter.adaptiverule == :utr && iter.initializerule == :undef ||
        throw(ArgumentError("mainstrategy, adaptiverule and initializerule are for strategy=:adaptive"))
    iter.rho_initializer in (:constant, :secant) ||
        throw(ArgumentError("rho_initializer must be :constant or :secant"))
    iter.itermax >= 0 || throw(ArgumentError("itermax must be nonnegative"))
    0 < iter.eta < 1/32 || throw(ArgumentError("eta must be in (0, 1/32)"))
    1/4 < iter.xi < 1 || throw(ArgumentError("xi must be in (1/4, 1)"))
    for key in (:tol, :rho_initial, :rho_minimum, :secant_step)
        value = getfield(iter, key)
        isfinite(value) && value > 0 || throw(ArgumentError("$key must be finite and positive"))
    end
    for key in (:gamma_increase, :gamma_decrease)
        value = getfield(iter, key)
        isfinite(value) && value > 1 || throw(ArgumentError("$key must be finite and greater than one"))
    end
end

# Factorization needs the full matrix. Materialize columns only for Hv-only
# callers, using the package's in-place hvp(x, v, out) interface.
function utr_model!(iter, x)
    iter.model_ready && return
    if isnothing(iter.H)
        n = length(x)
        H = Matrix{Float64}(undef, n, n)
        v, out = zeros(n), zeros(n)
        for j in 1:n
            v[j] = 1
            iter.hvp(x, v, out)
            H[:, j] = out
            v[j] = 0
        end
    else
        H = iter.H(x)
    end
    TRS.prepare_cholesky!(iter.workspace, Symmetric(H))
    iter.model_ready = true
end

function initial_utr_penalty(iter, state)
    initial = max(iter.rho_initial, iter.rho_minimum)
    if iter.rho_initializer == :constant || (iter.strategy == :simple && state.ϵ <= iter.tol)
        return initial
    end
    utr_model!(iter, state.x)
    direction = state.ϵ > 1e-16 ? -state.∇f : ones(length(state.x))
    direction *= iter.secant_step / norm(direction)
    gplus = iter.g(state.x + direction)
    estimate = approximate_lip(direction, state.∇f, gplus, iter.workspace.matrix)
    return isfinite(estimate) && estimate > 0 ? max(iter.rho_minimum, sqrt(estimate)) : initial
end

# Strategy 2.1 with the adaptive penalty, or Strategy 4.1 (Table 2).
# The returned shift and radius already include the gradient scaling.
function utr_parameters(iter, G, penalty)
    scale = sqrt(max(G, iter.tol))
    if iter.strategy == :simple
        return (penalty / 3) * scale, scale / (3 * penalty), :first_order_regularized
    end
    ws = iter.workspace
    t = penalty * scale
    isfinite(t) && t > 0 || throw(ArgumentError("invalid curvature threshold"))
    empty!(ws.retained_factors)
    above_lower = TRS._positive_definite!(ws, t; retain=G >= iter.tol)
    if G < iter.tol
        above_lower && return 0.0, 0.0, :second_order
        return 0.0, scale / (2 * penalty), :small_gradient_negative_curvature
    elseif !above_lower
        return 0.0, scale / (2 * penalty), :negative_curvature
    elseif TRS._positive_definite!(ws, -t)
        empty!(ws.retained_factors)
        return 0.0, scale / (2 * penalty), :positive_curvature
    end
    return t, scale / (4 * penalty), :regularized
end

# Properties 2.1 and 4.1, including the convex bound (4.3).
function utr_acceptable(iter, G, Gnext, df, penalty, multiplier, step_norm)
    df >= 0 || return false
    scale = max(G, iter.tol)
    decrease = df >= (iter.eta / penalty) * scale^(3/2)
    contraction = G >= iter.tol && Gnext <= iter.xi * G
    bound = iter.convex ? G / iter.xi : iter.xi * scale + multiplier * step_norm
    return (decrease || contraction) && Gnext <= bound
end

function finish_utr_trial!(iter, state)
    if state.reason == :running
        if iter.strategy == :simple && state.ϵ <= iter.tol
            state.reason = :first_order
        elseif iter.strategy == :ne && state.ϵ < iter.tol
            # The certificate must be for the returned point, including x0.
            # If the test fails, reuse this model to take a negative-curvature step.
            utr_model!(iter, state.x)
            if TRS._positive_definite!(iter.workspace, state.penalty * sqrt(iter.tol))
                state.strategy_case = :second_order
                state.curvature_certified = true
                state.reason = :second_order
            end
        end
    end
    state.cholesky_factorizations = iter.workspace.numeric_factorizations
    state.t = (Dates.now() - iter.t).value / 1e3
    counting(iter, state)
    return state, state
end

function iterate_paper_utr(iter, state)
    utr_model!(iter, state.x)
    penalty = state.penalty
    for j in 0:iter.itermax
        if (Dates.now() - iter.t).value / 1e3 >= iter.maxtime
            state.reason = :max_time
            return finish_utr_trial!(iter, state)
        end
        shift, radius, branch = utr_parameters(iter, state.ϵ, penalty)
        state.strategy_case = branch
        state.penalty = penalty
        if branch == :second_order
            # A larger penalty on a retry can change the curvature threshold.
            state.curvature_certified = true
            state.reason = :second_order
            return finish_utr_trial!(iter, state)
        end
        trial = TRS.solve_cholesky_subproblem!(iter.workspace, state.∇f, shift, radius, iter)
        state.spectral_fallbacks += trial.spectral_fallbacks
        state.kₜ = j + 1
        state.k₂ += 1
        if trial.converged
            x = state.x + trial.step
            fx = iter.f(x)
            grad = iter.g(x)
            Gnext = norm(grad)
            df = state.fx - fx
            step_norm = norm(trial.step)
            if utr_acceptable(iter, state.ϵ, Gnext, df, penalty, trial.multiplier, step_norm)
                state.r = radius / sqrt(max(state.ϵ, iter.tol))
                state.z, state.fz, state.∇fz = state.x, state.fx, state.∇f
                state.x = state.y = x
                # A gradient callback may return the same buffer at every trial.
                state.fx, state.∇f, state.ϵ = fx, copy(grad), Gnext
                state.d, state.Δₙ, state.θ = trial.step, step_norm, trial.multiplier
                state.σ, state.Δ = shift, radius
                state.df, state.dq = df, trial.predicted_decrease
                state.ρ = iszero(state.dq) ? 0.0 : df / state.dq
                state.penalty = max(iter.rho_minimum, penalty / iter.gamma_decrease)
                state.k += 1
                iter.model_ready = false
                return finish_utr_trial!(iter, state)
            end
        end
        if j == iter.itermax
            state.status = false
            state.reason = trial.converged ? :inner_loop_failed : :subproblem_not_converged
            return finish_utr_trial!(iter, state)
        end
        penalty *= iter.gamma_increase
    end
end
