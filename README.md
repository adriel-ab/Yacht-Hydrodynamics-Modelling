# Yacht Hydrodynamics Modeling: Residuary Resistance Prediction

## Project Purpose

This repository contains a computational engineering workflow to predict residuary resistance per unit displacement ($R_R / \Delta$) across the Delft Systematic Yacht Hull Series dataset. The project evaluates analytical wave-resistance physics, machine learning regression, and a physics-guided neural network—strictly bounded to observed dataset ranges—alongside interactive 3D hull visualisers.

## Environment Setup and Dependencies

This project requires Python and the packages pinned in [`requirements.txt`](requirements.txt). Install all dependencies using the following command:

```
python -m pip install -r requirements.txt
```

## Links

* [Main Project Home Page](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/)
  * [Interactive Hull Parameter Visualiser (Bounded Delft Series)](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/bounded.html)
  * [Interactive Hull Parameter Visualiser (Unstable, Extrapolation)](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/unstable.html)
  * [API Reference (`pdoc` & `pydoc`)](https://adriel-ab.github.io/Yacht-Hydrodynamics-Modelling/docs/)

## Source Data & Features

Models are trained and evaluated on the **Yacht Hydrodynamics** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/yacht+hydrodynamics) (`doi:10.24432/C5XG7R`), originating from the Delft Systematic Yacht Hull Series (DSYHS) experiments by Gerritsma, Onnink, & Versluis (1981) at the Delft Ship Hydromechanics Laboratory.

* **Observations:** $308$ experiments across $22$ distinct hull forms derived from a parent hull related to the *Standfast 43* (designed by Frans Maas).
* **Missing Values:** None.
* **Task:** Multivariate regression predicting residuary resistance from hull geometry coefficients and dimensionless speed.

### Input Features ($6$)

| # | Symbol | Feature Name | Units / Scale | UCI Source Range | Description |
| :---: | :---: | :--- | :--- | :---: | :--- |
| 1 | $\text{LCB}$ | Longitudinal position of the center of buoyancy | Adimensional ($\%$ of $L_{WL}$) | $[-5.00,\, 0.00]$ | Longitudinal centroid of displaced volume relative to midships (negative values lie aft of midships). |
| 2 | $C_p$ | Prismatic coefficient | Adimensional | $[0.530,\, 0.600]$ | Ratio of displaced volume to a prism of length $L_{WL}$ and maximum submerged cross-sectional area; captures longitudinal volume fullness. |
| 3 | $L / \nabla^{1/3}$ | Length-displacement ratio | Adimensional | $[4.34,\, 5.14]$ | Waterline length divided by the cube root of displacement volume; measures overall hull slenderness. |
| 4 | $B / T$ | Beam-draught ratio | Adimensional | $[2.81,\, 5.35]$ | Ratio of waterline beam ($B$) to hull draught ($T$); reflects transverse proportions and shallowness. |
| 5 | $L / B$ | Length-beam ratio | Adimensional | $[2.73,\, 3.64]$ | Planform aspect ratio of waterline length ($L$) to beam ($B$); governs entrance and run fineness. |
| 6 | $Fr$ | Froude number | Adimensional | $[0.125,\, 0.450]$ | Dimensionless speed ($V / \sqrt{g L}$) governing Kelvin wave wavelength and wave-making intensity. |

### Output Feature ($1$)

| # | Symbol | Target Name | Units / Scale | UCI Source Range | Description |
| :---: | :---: | :--- | :--- | :---: | :--- |
| 7 | $R_R / \Delta$ | Residuary resistance per unit weight of displacement | Adimensional (tabulated as $1000 \cdot R_R / \Delta$) | $[0.01,\, 62.42]$ | Measured wave-making and form-related resistance remaining after subtracting frictional resistance, normalized by displacement weight. |

> **Note on Visualiser Bounds:** The interactive visualisers (`bounded.html` and `unstable.html`) currently reference slightly narrower bounds for three geometric features ($L / \nabla^{1/3} \in [4.39,\, 5.14]$, $B / T \in [2.81,\, 4.00]$, and $L / B \in [2.73,\, 3.46]$) than the full $308$-row UCI dataset listed above. Update those constants if you want the visualiser limits to match the complete source domain.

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