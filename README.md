# Yacht Hydrodynamics Modeling & Hull Parameter Optimizer

An end-to-end modeling, evaluation, visualization, and interactive optimization pipeline for predicting **residuary resistance per unit displacement** ($R_R / \Delta$) across the **Delft Systematic Yacht Hull Series**. Every model and interactive control is constrained to observed dataset bounds to avoid out-of-range extrapolation and enforce physical plausibility.

## Repository Architecture

```
├── .github/
│   └── workflows/
│       └── pages.yml                 # Automated GitHub Pages build & deploy workflow
├── index.html                        # Interactive browser/app isometric 3D hull optimizer & visualiser
├── data/
│   ├── curve3_selected_model.json    # Cached Curve 3 candidate sweep & winning ML estimator
│   └── optimal_model.json            # Cached 4-curve 5-fold GroupKFold evaluation & optimal model
├── docs/                             # Generated pydoc HTML reference pages + landing page (docs/index.html)
├── figures/                          # Locked static evaluation plots (managed via .gitattributes)
│   ├── curve3_model_selection_grid.png
│   ├── optimal_model_parity_grid.png
│   ├── optimal_figure.png
│   └── resistance_comparison_all_4_curves.png
└── src/
    ├── data_loader.py                # Dataset loading, feature/target split, interior Fr mask
    ├── phys_equations.py             # Analytical Havelock wave-resistance equations & feature unpacking
    ├── phys_model.py                 # Curve 1: Calibrated Havelock physics model
    ├── extrapolation_regression.py   # Curve 2: Interior-Fr detrended residual regression
    ├── model_selection.py            # Curve 3 bounded hyperparameter sweep & proportional scoring
    ├── full_regression.py            # Curve 3 5-fold GroupKFold evaluation from cached winner
    ├── pgnn_model.py                 # Curve 4: Physics-Guided Neural Network (PgNN)
    ├── optimal_model.py              # Final 4-curve accuracy-weighted evaluation & caching
    ├── figures.py                    # Centralized plotting for Curve 3 grid, 2x2 parity & 4-curve sweep
    └── optimal_figures.py            # Standalone plot of cached optimal model vs. unseen hull
```

## Four-Curve Modeling Progression

1. **Curve 1 — Havelock Physics Backbone (`src/phys_model.py`, `src/phys_equations.py`)**: Calibrates the analytical Havelock wave-resistance formulation in log-space across the full Froude range ($Fr$), capturing smooth wave-making growth and positive resistance scaling.

2. **Curve 2 — Restricted-Froude Detrended Residual Model (`src/extrapolation_regression.py`)**: Trained on the interior Froude slice using a log-linear trend plus a non-linear residual learner (`SVR`, `DecisionTreeRegressor`, or `MLPRegressor`) selected via inner hull-grouped cross-validation to evaluate tail extrapolation behavior.

3. **Curve 3 — Tuned Log-Target ML Benchmark (`src/model_selection.py`, `src/full_regression.py`)**: Sweeps bounded hyperparameter grids across eight candidate model families (`Cubic Spline Ridge`, `Polynomial Ridge`, `Bayesian Ridge Poly`, `RBF SVR`, `Kernel Ridge (RBF)`, `Gaussian Process (Matern 1.5)`, `Gaussian Process (Matern 2.5)`, and `MLP Neural Network`) using proportional scoring across `RMSE`, `MAE`, $R^2$, and runtime (`0.30 / 0.30 / 0.30 / 0.10`), caching results to `data/curve3_selected_model.json`.

4. **Curve 4 — Physics-Guided Neural Network (`src/pgnn_model.py`)**: Couples the Havelock analytical prior and wave-number scaling ($1 / Fr^2$) with a `tanh` residual network trained via `L-BFGS-B` on a composite loss incorporating empirical log-residual error, monotonicity enforcement ($\partial(R_R / \Delta)/\partial Fr \ge 0$), boundary anchoring, and Duan's smearing correction.

## Final Optimal Model Selection (`src/optimal_model.py`)

`src/optimal_model.py` evaluates Curves 1–4 across identical 5-fold `GroupKFold` hull splits (preventing hull leakage across folds) and scores candidates purely on predictive accuracy—splitting weights equally across **RMSE** ($1/3$), **MAE** ($1/3$), and $R^2$ ($1/3$) with zero runtime penalty. Results and out-of-fold predictions are written to `data/optimal_model.json` and loaded by `optimal_model()` and `load_optimal_model_metadata()`.

## Visualizations & Figures (`src/figures.py` & `src/optimal_figures.py`)

All plotting logic lives in `src/figures.py` and `src/optimal_figures.py`:

* `figures/curve3_model_selection_grid.png` — $2 \times 4$ out-of-fold parity grid across all eight Curve 3 candidate families.

* `figures/optimal_model_parity_grid.png` — $2 \times 2$ out-of-fold parity comparison across Curves 1–4 from `data/optimal_model.json`.

* `figures/resistance_comparison_all_4_curves.png` — Froude sweep comparison across all four curves against experimental tow-tank points on a held-out hull, with Curve 2's interior training window shaded.

* `figures/optimal_figure.png` — Standalone comparison of the cached optimal model against experimental measurements on an unseen held-out hull.

> **Note:** Static PNGs in `figures/` are marked `binary` in `.gitattributes` to keep committed figures locked in place.

## Interactive Browser & App Visualiser (`index.html`)

Open `index.html` directly in any browser, serve it locally, or wrap it in a desktop window (`pywebview` or browser `--app` mode) to explore bounded hull parameters:

* **Dataset-Bounded Sliders**: All six inputs—`LCB`, `Cp`, `L / \nabla^{1/3}`, `B / T`, `L / B`, and `Fr`—are clamped strictly to dataset bounds with individual per-parameter **Reset** buttons and a **Reset All Sliders** action.

* **Progressive Optimization & Gated Output**:

  * **0 of 6 modified (Default State)**: No features modified and no final output shown.

  * **1–5 of 6 modified**: Automatically optimizes unmodified features within dataset bounds while keeping the final output hidden.

  * **6 of 6 modified**: Displays the predicted residuary resistance ($R_R / \Delta$) and operating regime.

* **Isometric 3D Hull Visualiser & Reference Figures**: Renders an isometric 3D hull projection with waterline and Kelvin wave cues (bold text for modified parameters, plain text for unmodified/optimised parameters without pointer lines), a bounds status ledger, and a 6-card reference gallery of individual parameter diagrams and descriptions at the bottom of the page.

## GitHub Pages Deployment (`index.html` & `docs/`)

The workflow in `.github/workflows/pages.yml` regenerates the `pydoc` HTML reference pages into `docs/`, packages `index.html` and `docs/` (including `docs/index.html`) into a static site artifact, and deploys to GitHub Pages on pushes to `main` (with **Settings → Pages → Source** set to **GitHub Actions** and the Custom domain field left blank):

* **Hull Parameter Optimizer & Visualiser**: `https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/`
* **API Reference (`pydoc`)**: `https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/docs/`

## Running & API Documentation

```
# Activate virtual environment
.venv\Scripts\Activate.ps1

# Run Curve 3 selection, final 4-curve optimal evaluation, and figure generation
python src/model_selection.py
python src/optimal_model.py
python src/figures.py
python src/optimal_figures.py

# Generate pydoc HTML API documentation into docs/
python -m pydoc -w src.data_loader src.extrapolation_regression src.figures src.full_regression src.model_selection src.optimal_figures src.optimal_model src.pgnn_model src.phys_equations src.phys_model
Move-Item -Force src.*.html docs/
```