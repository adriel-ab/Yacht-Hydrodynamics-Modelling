"""Calibrated analytical Havelock wave-resistance model (Curve 1)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    extract_features_and_target,
    load_yacht_hydrodynamics_data,
)
from src.phys_equations import (  # noqa: E402
    HAVELOCK_PARAMETER_NAMES,
    evaluate_havelock_from_features,
)


class HavelockPhysicsModel(BaseEstimator, RegressorMixin):
    """Calibrated analytical Havelock wave-resistance regressor (Curve 1).

    Parameters
    ----------
    fit_in_log_space : bool, optional
        If True, calibrates parameters against ``ln(R_R / Delta)`` so relative
        percentage errors are weighted evenly across low and high Froude
        regimes, applying Duan's smearing factor upon re-transformation.
    max_evaluations : int, optional
        Maximum function evaluations permitted in ``scipy.optimize.curve_fit``.
    """

    def __init__(
        self,
        fit_in_log_space: bool = True,
        max_evaluations: int = 20000,
    ) -> None:
        self.fit_in_log_space = fit_in_log_space
        self.max_evaluations = max_evaluations

    def fit(
        self,
        feature_matrix: pd.DataFrame | np.ndarray,
        target_values: pd.Series | np.ndarray,
    ) -> "HavelockPhysicsModel":
        """Calibrate the 7 Havelock constants strictly on training data."""
        target_array = np.asarray(target_values, dtype=float)

        initial_guess = np.array([100.0, 2.0, 0.5, -1.0, 1.0, 0.1, -0.05])
        lower_bounds = np.array([1e-6, -2.0, 0.01, -10.0, -10.0, -5.0, -2.0])
        upper_bounds = np.array([1e6, 12.0, 5.0, 10.0, 10.0, 5.0, 2.0])

        if self.fit_in_log_space:

            def objective_wrapper(
                inputs: pd.DataFrame | np.ndarray, *theta: float
            ) -> np.ndarray:
                raw_prediction = evaluate_havelock_from_features(
                    inputs, np.asarray(theta)
                )
                return np.log(np.maximum(raw_prediction, 1e-12))

            fit_target = np.log(target_array)
        else:

            def objective_wrapper(
                inputs: pd.DataFrame | np.ndarray, *theta: float
            ) -> np.ndarray:
                return evaluate_havelock_from_features(inputs, np.asarray(theta))

            fit_target = target_array

        optimized_parameters, parameter_covariance = curve_fit(
            f=objective_wrapper,
            xdata=feature_matrix,
            ydata=fit_target,
            p0=initial_guess,
            bounds=(lower_bounds, upper_bounds),
            maxfev=self.max_evaluations,
        )

        self.calibrated_parameters_ = optimized_parameters
        self.parameter_covariance_ = parameter_covariance

        if self.fit_in_log_space:
            uncorrected_train_predictions = evaluate_havelock_from_features(
                feature_matrix, self.calibrated_parameters_
            )
            log_residuals = np.log(target_array) - np.log(
                np.maximum(uncorrected_train_predictions, 1e-12)
            )
            self.smearing_factor_ = float(np.mean(np.exp(log_residuals)))
        else:
            self.smearing_factor_ = 1.0

        return self

    def predict(self, feature_matrix: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict residuary resistance using calibrated Havelock constants."""
        if not hasattr(self, "calibrated_parameters_"):
            raise RuntimeError("HavelockPhysicsModel must be fitted before predict().")

        raw_predictions = evaluate_havelock_from_features(
            feature_matrix, self.calibrated_parameters_
        )
        return self.smearing_factor_ * raw_predictions

    def get_named_parameters(self) -> dict[str, float]:
        """Return calibrated physical parameters mapped to descriptive names."""
        if not hasattr(self, "calibrated_parameters_"):
            raise RuntimeError("HavelockPhysicsModel must be fitted first.")

        return dict(
            zip(HAVELOCK_PARAMETER_NAMES, self.calibrated_parameters_.tolist())
        )


if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )

    group_kfold = GroupKFold(n_splits=5)
    fold_rmse_scores: list[float] = []
    fold_mape_scores: list[float] = []

    for train_indices, test_indices in group_kfold.split(
        feature_dataframe, target_series, hull_group_series
    ):
        havelock_model = HavelockPhysicsModel(fit_in_log_space=True)
        havelock_model.fit(
            feature_dataframe.iloc[train_indices],
            target_series.iloc[train_indices],
        )
        test_predictions = havelock_model.predict(
            feature_dataframe.iloc[test_indices]
        )
        fold_rmse_scores.append(
            root_mean_squared_error(target_series.iloc[test_indices], test_predictions)
        )
        fold_mape_scores.append(
            mean_absolute_percentage_error(
                target_series.iloc[test_indices], test_predictions
            )
        )

    print("=== Curve 1: Havelock Wave-Resistance Model (5-Fold GroupKFold) ===")
    print(f"Mean Unseen-Hull RMSE: {np.mean(fold_rmse_scores):.4f}")
    print(f"Mean Unseen-Hull MAPE: {np.mean(fold_mape_scores):.2%}")

    full_fit_model = HavelockPhysicsModel(fit_in_log_space=True).fit(
        feature_dataframe, target_series
    )
    print("\nCalibrated Full-Dataset Parameters:")
    for parameter_name, parameter_value in full_fit_model.get_named_parameters().items():
        print(f"  {parameter_name}: {parameter_value:.5f}")
    print(f"  duan_smearing_factor: {full_fit_model.smearing_factor_:.5f}")