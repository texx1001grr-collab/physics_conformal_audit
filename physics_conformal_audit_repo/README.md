# Physics-Gated Conformal Auditing for 1D Heat Equation Surrogates

Reproducible research benchmark studying how split conformal prediction corridors fail under Out-of-Distribution (OOD) shifts in physics surrogates, and how physics-based violation checks (boundary conditions, energy dissipation, smoothness) act as a lightweight failure detector and abstention gate.

## Structure
- `sim/heat_1d.py` — Exact Fourier solver for 1D Heat Equation ($u(0)=u(1)=0$).
- `models/ensemble_elm.py` — 5-model Ridge-ELM neural surrogate ensemble.
- `eval/metrics.py` — Split conformal metrics, physics violation index, and physics-gated abstention.
- `run_experiment.py` — Full reproducible experiment pipeline (`seed = 42`).
- `outputs/metrics_summary.json` — Generated summary metrics.

## Quickstart
```bash
pip install numpy scipy matplotlib
python run_experiment.py
```

## Key Findings (`seed = 42`, target coverage = 90%)
- **OOD: High Alpha** causes silent under-coverage (69.2% vs 88.5% ID).
- **OOD: Noise** inflates average corridor width ~60x (33.29 vs 0.55 ID).
- **Physics Violation Index** strongly tracks true error under shifts (Spearman $\rho = 0.749$ to $0.856$).
