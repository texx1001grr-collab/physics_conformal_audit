import numpy as np
from scipy.stats import spearmanr

def compute_physics_violation(u_pred, u0_obs, x_grid):
    """Physics-based violation score: Dirichlet BCs + energy dissipation + smoothness."""
    bc_viol = np.abs(u_pred[:, 0]) + np.abs(u_pred[:, -1])
    dx = x_grid[1] - x_grid[0]
    E0 = np.trapz(u0_obs ** 2, dx=dx, axis=1)
    Et = np.trapz(u_pred ** 2, dx=dx, axis=1)
    energy_viol = np.maximum(0.0, Et - E0)
    d2u = np.diff(u_pred, n=2, axis=1) / (dx ** 2)
    roughness = np.mean(np.abs(d2u), axis=1)
    score = bc_viol + 2.0 * energy_viol + 0.01 * roughness
    return bc_viol, energy_viol, roughness, score

def evaluate_split(name, models, predict_fn, X, y, x_grid, q_hat, phys_threshold=None):
    mu, std = predict_fn(models, X)
    abs_err = np.abs(y - mu)
    rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
    mae = float(np.mean(abs_err))

    half_width = q_hat * (std + 1e-3)
    covered = np.all(abs_err <= half_width, axis=1)
    coverage = float(np.mean(covered))
    avg_width = float(np.mean(2.0 * half_width))

    _, _, _, phys_score = compute_physics_violation(mu, X[:, :-1], x_grid)
    max_err_per_sample = np.max(abs_err, axis=1)
    corr, _ = spearmanr(phys_score, max_err_per_sample)

    res = {
        "split": name,
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "Coverage_%": round(coverage * 100, 1),
        "Avg_Width": round(avg_width, 4),
        "Mean_Phys_Score": round(float(np.mean(phys_score)), 4),
        "Spearman_Phys_vs_Err": round(float(corr), 3),
    }

    # Physics-gated abstention baseline
    if phys_threshold is not None:
        keep_mask = phys_score <= phys_threshold
        abstain_rate = float(1.0 - np.mean(keep_mask))
        if np.any(keep_mask):
            res["Gated_Abstain_%"] = round(abstain_rate * 100, 1)
            res["Gated_Coverage_%"] = round(float(np.mean(covered[keep_mask])) * 100, 1)
            res["Gated_RMSE"] = round(float(np.sqrt(np.mean((y[keep_mask] - mu[keep_mask]) ** 2))), 4)
        else:
            res["Gated_Abstain_%"] = 100.0
            res["Gated_Coverage_%"] = None
            res["Gated_RMSE"] = None

    return res, {"mu": mu, "y": y, "phys_score": phys_score, "max_err": max_err_per_sample}
