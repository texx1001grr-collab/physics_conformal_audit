import json
import numpy as np
import matplotlib.pyplot as plt
from sim.heat_1d import simulate_heat_batch
from models.ensemble_elm import fit_ensemble_elm, predict_ensemble
from eval.metrics import compute_physics_violation, evaluate_split

SEED = 42

def main():
    X_train, y_train, _, x_grid = simulate_heat_batch(1500, alpha_range=(0.01, 0.05), noise_std=0.0, seed=1)
    X_cal, y_cal, _, _ = simulate_heat_batch(400, alpha_range=(0.01, 0.05), noise_std=0.0, seed=2)
    X_id, y_id, _, _ = simulate_heat_batch(400, alpha_range=(0.01, 0.05), noise_std=0.0, seed=3)

    X_ood_noise, y_ood_noise, _, _ = simulate_heat_batch(400, alpha_range=(0.01, 0.05), noise_std=0.25, seed=4)
    X_ood_alpha, y_ood_alpha, _, _ = simulate_heat_batch(400, alpha_range=(0.08, 0.16), noise_std=0.0, seed=5)
    X_ood_both, y_ood_both, _, _ = simulate_heat_batch(400, alpha_range=(0.08, 0.16), noise_std=0.20, seed=6)

    models = fit_ensemble_elm(X_train, y_train, n_models=5, hidden_dim=128, reg=1e-2, seed=SEED)

    # Split Conformal Calibration
    alpha_conf = 0.10
    mu_cal, std_cal = predict_ensemble(models, X_cal)
    scores_cal = np.max(np.abs(y_cal - mu_cal) / (std_cal + 1e-3), axis=1)
    q_hat = float(np.quantile(scores_cal, 1.0 - alpha_conf))

    # Physics abstention threshold (90th percentile of clean calibration physics score)
    _, _, _, phys_cal = compute_physics_violation(mu_cal, X_cal[:, :-1], x_grid)
    phys_thresh = float(np.quantile(phys_cal, 0.90))

    splits = [
        ("ID (Clean)", X_id, y_id),
        ("OOD: Noise", X_ood_noise, y_ood_noise),
        ("OOD: High Alpha", X_ood_alpha, y_ood_alpha),
        ("OOD: Both", X_ood_both, y_ood_both),
    ]

    summary_rows = []
    for name, X_s, y_s in splits:
        row, _ = evaluate_split(name, models, predict_ensemble, X_s, y_s, x_grid, q_hat, phys_threshold=phys_thresh)
        summary_rows.append(row)

    with open("outputs/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "q_hat": q_hat, "phys_threshold": phys_thresh, "results": summary_rows}, f, indent=2, ensure_ascii=False)

    print("Calibration q_hat:", round(q_hat, 4))
    print("Physics abstention threshold (90th pct ID):", round(phys_thresh, 4))
    for r in summary_rows:
        print(r)

if __name__ == "__main__":
    main()
