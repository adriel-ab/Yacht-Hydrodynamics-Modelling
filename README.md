# Yacht Hydrodynamics Modeling: Residuary Resistance Prediction

## Project Purpose

This repository contains a computational engineering workflow to predict residuary resistance per unit displacement ($R_R / \Delta$) across the Delft Systematic Yacht Hull Series dataset. The project evaluates analytical wave-resistance physics, machine learning regression, and a physics-guided neural network—strictly bounded to observed dataset ranges—alongside an interactive 3D hull visualiser.

## Environment Setup and Dependencies

This project requires Python and the packages pinned in [`requirements.txt`](requirements.txt) (including `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `pytest`, and `ucimlrepo`). Install all dependencies using the following command:

```bash
python -m pip install -r requirements.txt
```

## Links

* [Interactive Hull Parameter Visualiser (Bounded Delft Series)](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/)

* [Interactive Hull Parameter Visualiser (Unstable, extrapolation)](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/unstable.html "null")

* [API Reference (`pdoc` & `pydoc`)](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/docs/)

## Physics Equations

$$Fr = \frac{V}{\sqrt{g L}}, \qquad \gamma = \frac{1}{Fr^2}$$

$$\frac{R_R}{\Delta} = A \, Fr^{p} \exp\!\left(-\frac{\alpha}{Fr^2}\right) \left[1 + \beta \cos\!\left(\frac{\omega}{Fr^2} + \phi\right)\right] \left(\frac{L}{\nabla^{1/3}}\right)^{b_1} C_p^{b_2} \left(\frac{B}{T}\right)^{b_3} \left(\frac{L}{B}\right)^{b_4} \exp(b_5 \, \text{LCB})$$

$$\ln\!\left(\frac{R_R}{\Delta}\right) = \ln\!\left(\frac{R_{R,\text{phys}}}{\Delta}\right) + f_{\theta}\!\left(\mathbf{x},\, \frac{1}{Fr^2}\right)$$

$$\frac{\partial (R_R / \Delta)}{\partial Fr} \ge 0, \qquad \widehat{\left(\frac{R_R}{\Delta}\right)} = \hat{S} \exp\!\left(\widehat{\ln(R_R / \Delta)}\right), \quad \hat{S} = \frac{1}{N}\sum_{i=1}^{N} e^{\varepsilon_i}$$

## Curve Summary

* **Curve 1 — Havelock Physics Backbone (`src/phys_model.py`, `src/phys_equations.py`)**: Calibrates the analytical Havelock wave-resistance equations in log-space across the full Froude range ($Fr$).
* **Curve 2 — Restricted-Froude Detrended Model (`src/extrapolation_regression.py`)**: Fits a log-linear trend plus a non-linear residual learner (`SVR`, `DecisionTreeRegressor`, or `MLPRegressor`) on the interior $Fr$ window to assess tail extrapolation.
* **Curve 3 — Tuned Log-Target ML Benchmark (`src/model_selection.py`, `src/full_regression.py`)**: Evaluates bounded hyperparameter grids across eight log-target regression families over all hulls.
* **Curve 4 — Physics-Guided Neural Network (`src/pgnn_model.py`)**: Couples the Havelock analytical prior and $1/Fr^2$ wave-number scaling with a `tanh` residual network trained via `L-BFGS-B` under monotonicity ($\partial(R_R/\Delta)/\partial Fr \ge 0$), boundary anchoring, and Duan smearing.

## Model Selection Summary

* **Curve 3 Estimator Selection (`src/model_selection.py`)**: Benchmarks eight candidate families (`Cubic Spline Ridge`, `Polynomial Ridge`, `Bayesian Ridge Poly`, `RBF SVR`, `Kernel Ridge (RBF)`, `Gaussian Process (Matern 1.5)`, `Gaussian Process (Matern 2.5)`, and `MLP Neural Network`) using proportional scoring across `RMSE` ($0.30$), `MAE` ($0.30$), $R^2$ ($0.30$), and runtime ($0.10$), caching the winning model to `data/curve3_selected_model.json`.
* **Final Optimal Curve Selection (`src/optimal_model.py`)**: Compares Curves 1–4 across identical 5-fold `GroupKFold` hull splits (preventing hull leakage) using equal accuracy-only weights across `RMSE` ($1/3$), `MAE` ($1/3$), and $R^2$ ($1/3$), saving results to `data/optimal_model.json`.