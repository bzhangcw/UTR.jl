# Adapted from Blitz-Jiang/universal-trust-region-experiment, commit 6f9027b.
# Copyright (c) 2026 Yuntian Jiang, Chuwen Zhang. MIT license (see LICENSE).

function spectral_step(
    eigenvalues, projected_gradient, multiplier, tolerance;
    singular_tolerance=zero(multiplier),
    gradient_tolerance=tolerance * max(norm(projected_gradient), eps(eltype(projected_gradient))),
)
    step = similar(projected_gradient)
    for index in eachindex(eigenvalues)
        denominator = eigenvalues[index] + multiplier
        if abs(denominator) <= singular_tolerance
            if abs(projected_gradient[index]) <= gradient_tolerance
                step[index] = zero(eltype(step))
            else
                return nothing
            end
        else
            step[index] = -projected_gradient[index] / denominator
        end
    end
    return step
end

function solve_projected_trust_region(
    eigenvalues,
    projected_gradient,
    radius,
    tolerance,
)
    base_multiplier = max(zero(eltype(eigenvalues)), -minimum(eigenvalues))
    shifted_eigenvalues = eigenvalues .+ base_multiplier
    spectral_scale = max(maximum(abs, eigenvalues), base_multiplier)
    # LAPACK may split a repeated leftmost eigenvalue by a few ulps. Only
    # discard a component if its contribution fits the stationarity budget;
    # the resulting candidate still has to pass the full-space KKT check.
    singular_tolerance = base_multiplier > 0 ?
        64 * eps(eltype(eigenvalues)) * spectral_scale : zero(base_multiplier)
    gradient_tolerance = tolerance * max(
        norm(projected_gradient), base_multiplier * radius,
        eps(eltype(projected_gradient)),
    )
    projected_step = spectral_step(
        shifted_eigenvalues, projected_gradient, zero(base_multiplier), tolerance;
        singular_tolerance=singular_tolerance,
        gradient_tolerance=gradient_tolerance,
    )

    radius_tolerance = tolerance * radius
    if projected_step !== nothing && norm(projected_step) <= radius
        if base_multiplier > 0 && norm(projected_step) < radius
            leftmost = argmin(eigenvalues)
            other_norm_squared =
                norm(projected_step)^2 - projected_step[leftmost]^2
            boundary_component =
                sqrt(max(radius^2 - other_norm_squared, zero(radius)))
            projected_step[leftmost] =
                projected_gradient[leftmost] > 0 ?
                -boundary_component : boundary_component
        end
        return projected_step, base_multiplier, 1
    end

    # Solve for the nonnegative correction to the PSD threshold. Searching
    # directly in lambda loses all low bits when lambda is close to -lambda_min,
    # which can destroy complementarity even for a small three-dimensional model.
    lower = zero(base_multiplier)
    upper = norm(projected_gradient) / radius
    projected_upper =
        spectral_step(shifted_eigenvalues, projected_gradient, upper, tolerance)
    while projected_upper === nothing || norm(projected_upper) > radius
        upper *= 2
        isfinite(upper) || error("trust-region secular bracket overflowed")
        projected_upper =
            spectral_step(shifted_eigenvalues, projected_gradient, upper, tolerance)
    end

    iterations = 0
    while radius - norm(projected_upper) > radius_tolerance
        iterations += 1
        multiplier = (lower + upper) / 2
        (multiplier == lower || multiplier == upper) && break
        projected_step =
            spectral_step(shifted_eigenvalues, projected_gradient, multiplier, tolerance)
        if projected_step === nothing || norm(projected_step) > radius
            lower = multiplier
        else
            upper = multiplier
            projected_upper = projected_step
        end
        iterations >= 200 && error("trust-region secular equation did not converge")
    end

    return projected_upper, base_multiplier + upper, iterations
end

"""Check the full-space trust-region KKT conditions, with roundoff tolerances.

The minimum eigenvalue must come from the full Hessian spectrum, never a Ritz
value. A small projected residual alone is not a certificate of global optimality.
"""
function trust_region_kkt_satisfied(
    product,
    gradient,
    step,
    shift,
    radius,
    multiplier,
    lambda_minimum,
    options,
)
    all(isfinite, step) && isfinite(multiplier) || return false
    hessian_step = product(step)
    step_norm = norm(step)
    machine_epsilon = eps(float(eltype(step)))
    stationarity = norm(gradient + hessian_step + (shift + multiplier) * step)
    residual_scale = max(
        norm(gradient), norm(hessian_step),
        (abs(shift) + abs(multiplier)) * step_norm, machine_epsilon,
    )
    curvature_scale = max(one(multiplier), abs(lambda_minimum), abs(shift), abs(multiplier))
    complementarity_scale = max(norm(gradient), abs(multiplier) * step_norm, machine_epsilon)
    return stationarity <= options.subproblem_tolerance * residual_scale &&
           step_norm <= radius * (1 + options.trust_region_tolerance) &&
           multiplier >= 0 &&
           abs(multiplier * (step_norm - radius)) <=
               options.subproblem_tolerance * complementarity_scale &&
           lambda_minimum + shift + multiplier >= -64 * machine_epsilon * curvature_scale
end

function solve_trust_region_spectral(
    eigenvalues,
    vectors,
    gradient,
    shift,
    radius,
    options,
)
    shifted_eigenvalues = eigenvalues .+ shift
    projected_gradient = vectors' * gradient
    projected_step, multiplier, iterations = solve_projected_trust_region(
        shifted_eigenvalues,
        projected_gradient,
        radius,
        min(options.trust_region_tolerance, options.subproblem_tolerance / 8),
    )
    return vectors * projected_step, multiplier, iterations
end
