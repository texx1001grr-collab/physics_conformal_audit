import numpy as np

def fit_ensemble_elm(X_tr, y_tr, n_models=5, hidden_dim=128, reg=1e-2, seed=42):
    """Lightweight ensemble of Ridge-ELM neural surrogates."""
    models = []
    d_in = X_tr.shape[1]
    for m in range(n_models):
        mrng = np.random.default_rng(seed + m * 100)
        W = mrng.normal(0, 0.6, size=(d_in, hidden_dim))
        b = mrng.normal(0, 0.2, size=(1, hidden_dim))
        H = np.tanh(X_tr @ W + b)
        A = H.T @ H + reg * np.eye(hidden_dim)
        B = H.T @ y_tr
        W_out = np.linalg.solve(A, B)
        models.append((W, b, W_out))
    return models

def predict_ensemble(models, X):
    preds = []
    for W, b, W_out in models:
        H = np.tanh(X @ W + b)
        preds.append(H @ W_out)
    preds = np.stack(preds, axis=0)
    return preds.mean(axis=0), preds.std(axis=0)
