import numpy as np

def simulate_heat_batch(n_samples, nx=32, alpha_range=(0.01, 0.05), t_val=0.5, noise_std=0.0, seed=0):
    """Exact Fourier series solver for 1D Heat Equation with Dirichlet BCs u(0)=u(1)=0."""
    local_rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, nx)
    alphas = local_rng.uniform(alpha_range[0], alpha_range[1], size=(n_samples, 1))
    amps = local_rng.uniform(-1.0, 1.0, size=(n_samples, 3))

    u0 = np.zeros((n_samples, nx))
    ut_exact = np.zeros((n_samples, nx))
    for k in range(1, 4):
        mode = np.sin(k * np.pi * x)[None, :]
        a_k = amps[:, k-1:k]
        decay = np.exp(-alphas * ((k * np.pi) ** 2) * t_val)
        u0 += a_k * mode
        ut_exact += a_k * decay * mode

    u0_obs = u0 + local_rng.normal(0.0, noise_std, size=u0.shape)
    X = np.hstack([u0_obs, alphas])
    y = ut_exact
    return X, y, alphas, x
