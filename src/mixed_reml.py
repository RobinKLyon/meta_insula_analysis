"""Restricted maximum likelihood for the joint PBLT model."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


GROUPS = ("patient", "site_id", "site_band", "site_outcome", "trial_index")


def cross_products(group, n_effects):
    """Precompute the products of the fixed and random designs within a patient."""
    n = len(group)
    rows = np.arange(n)
    fixed = sparse.csr_matrix((np.ones(n), (rows, group["cell"])), shape=(n, n_effects))
    components, columns = [], []
    offset = 0
    for index, term in enumerate(GROUPS):
        codes, levels = pd.factorize(group[term])
        columns.append(codes + offset)
        components.extend([index] * len(levels))
        offset += len(levels)
    random = sparse.csr_matrix(
        (np.ones(n * len(GROUPS)), (np.tile(rows, len(GROUPS)), np.concatenate(columns))),
        shape=(n, offset),
    )
    y = group.response.to_numpy()
    return ((random.T @ random).toarray(),
            np.column_stack([(random.T @ fixed).toarray(), random.T @ y]),
            np.asarray(components), (fixed.T @ fixed).toarray(), fixed.T @ y, y @ y)


def fit_reml(data):
    """Profile out the cell means and residual variance in the Gaussian REML fit."""
    cells = pd.MultiIndex.from_frame(data[["band", "outcome", "position"]])
    codes, labels = pd.factorize(cells)
    size = len(labels)
    dof = len(data) - size
    if dof <= 0 or data.patient.nunique() < 2:
        raise ValueError("The joint model needs replicated observations and at least two patients.")
    groups = [cross_products(group, size) for _, group in data.assign(cell=codes).groupby("patient")]

    def profile(log_variances, estimates=False):
        xvx = np.zeros((size, size))
        xvy = np.zeros(size)
        yvy = 0.0
        logdet = 0.0
        # Woodbury identity for V = I + Z diag(variance ratios) Zᵀ.
        for random_cross, cross, components, xtx, xty, yty in groups:
            adjusted = random_cross.copy()
            log_ratios = log_variances[components]
            adjusted[np.diag_indices_from(adjusted)] += np.exp(-log_ratios)
            factor = cho_factor(adjusted, lower=True, overwrite_a=True, check_finite=False)
            logdet += 2 * np.log(np.diag(factor[0])).sum() + log_ratios.sum()
            correction = cross.T @ cho_solve(factor, cross, check_finite=False)
            xvx += xtx - correction[:-1, :-1]
            xvy += xty - correction[:-1, -1]
            yvy += yty - correction[-1, -1]
        effect_factor = cho_factor(xvx, check_finite=False)
        coefficients = cho_solve(effect_factor, xvy, check_finite=False)
        residual_variance = float((yvy - xvy @ coefficients) / dof)
        if residual_variance <= 0 or not np.isfinite(residual_variance):
            raise ValueError("The joint model has no estimable residual variance.")
        if estimates:
            covariance = cho_solve(effect_factor, np.eye(size), check_finite=False) * residual_variance
            return coefficients, covariance, residual_variance
        logdet_effects = 2 * np.log(np.diag(effect_factor[0])).sum()
        return (logdet + logdet_effects + dof * np.log(residual_variance)) / 2

    fitted = minimize(profile, np.log([0.1, 0.3, 1.0, 0.02, 0.05]), method="L-BFGS-B",
                      bounds=[(-18, 12)] * len(GROUPS), options={"maxiter": 250, "ftol": 1e-12})
    if not fitted.success:
        raise RuntimeError(f"All-bands REML did not converge: {fitted.message}")
    effects, covariance, residual_variance = profile(fitted.x, estimates=True)
    diagnostics = {
        "converged": True, "iterations": int(fitted.nit), "optimizer": "L-BFGS-B",
        "residual_variance": residual_variance,
        "random_variances": dict(zip(GROUPS, np.exp(fitted.x) * residual_variance)),
    }
    return labels, effects, covariance, diagnostics
