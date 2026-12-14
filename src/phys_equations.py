"""Havelock wave-making resistance equation and calibration wrapper (Curve 1 & Curve 4)."""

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

HAVELOCK_PARAMETER_NAMES = [
    "scale_coefficient_c1",
    "froude_exponent_n",
    "wave_barrier_decay_c2",
    "slenderness_exponent_a",
    "prismatic_exponent_b",
    "beam_draught_exponent_g",
    "buoyancy_center_coeff_d",
]


def havelock_wave_resistance(
    froude_number: np.ndarray,
    length_displacement_ratio: np.ndarray,
    prismatic_coefficient: np.ndarray,
    beam_draught_ratio: np.ndarray,
    longitudinal_center_of_buoyancy: np.ndarray,
    scale_coefficient: float,
    froude_exponent: float,
    wave_barrier_decay: float,
    slenderness_exponent: float,
    prismatic_exponent: float,
    beam_draught_exponent: float,
    buoyancy_center_coefficient: float,
) -> np.ndarray:
    """Compute dimensionless residuary resistance via Havelock wave-drag scaling.

    Models the exponential wave-making resistance barrier near hull speed
    (Fr ~ 0.40) coupled with power-law hull slenderness and fullness terms.
    Length-beam ratio (L/B) is omitted because it is algebraically coupled to
    length-displacement ratio and beam-draught ratio via displacement volume.

    Parameters
    ----------
    froude_number : np.ndarray
        Dimensionless Froude number Fr = V / sqrt(g * L).
    length_displacement_ratio : np.ndarray
        Hull slenderness ratio L / nabla**(1/3).
    prismatic_coefficient : np.ndarray
        Longitudinal fullness prismatic coefficient C_P.
    beam_draught_ratio : np.ndarray
        Beam-to-draught ratio B / T.
    longitudinal_center_of_buoyancy : np.ndarray
        Longitudinal center of buoyancy LCB (negative aft of amidships).
    scale_coefficient : float
        Leading proportionality constant c_1 > 0.
    froude_exponent : float
        Power-law velocity scaling exponent n.
    wave_barrier_decay : float
        Exponential wave-drag steepness constant c_2 > 0.
    slenderness_exponent : float
        Power-law exponent on L / nabla**(1/3).
    prismatic_exponent : float
        Power-law exponent on C_P.
    beam_draught_exponent : float
        Power-law exponent on B / T.
    buoyancy_center_coefficient : float
        Exponential sensitivity coefficient on LCB.

    Returns
    -------
    np.ndarray
        Predicted residuary resistance per unit displacement weight (R_R / Delta).
    """
    froude_squared = np.square(froude_number)
    wave_barrier_term = (froude_number**froude_exponent) * np.exp(
        -wave_barrier_decay / froude_squared
    )
    hull_geometry_term = (
        (length_displacement_ratio**slenderness_exponent)
        * (prismatic_coefficient**prismatic_exponent)
        * (beam_draught_ratio**beam_draught_exponent)
        * np.exp(buoyancy_center_coefficient * longitudinal_center_of_buoyancy)
    )
    return scale_coefficient * wave_barrier_term * hull_geometry_term


def unpack_hydrodynamic_features(
    feature_matrix: pd.DataFrame | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ordered hydrodynamic arrays from a DataFrame or NumPy matrix.

    Parameters
    ----------
    feature_matrix : pd.DataFrame or np.ndarray
        Input feature table containing the 6 yacht hydrodynamics predictors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Ordered tuple of ``(froude_number, length_displacement_ratio,
        prismatic_coefficient, beam_draught_ratio,
        longitudinal_center_of_buoyancy)``.
    """
    if isinstance(feature_matrix, pd.DataFrame):
        return (
            feature_matrix["froude_number"].to_numpy(dtype=float),
            feature_matrix["length_displacement_ratio"].to_numpy(dtype=float),
            feature_matrix["prismatic_coefficient"].to_numpy(dtype=float),
            feature_matrix["beam_draught_ratio"].to_numpy(dtype=float),
            feature_matrix["longitudinal_center_of_buoyancy"].to_numpy(dtype=float),
        )

    array_matrix = np.asarray(feature_matrix, dtype=float)
    return (
        array_matrix[:, 5],  # froude_number
        array_matrix[:, 2],  # length_displacement_ratio
        array_matrix[:, 1],  # prismatic_coefficient
        array_matrix[:, 3],  # beam_draught_ratio
        array_matrix[:, 0],  # longitudinal_center_of_buoyancy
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

    def evaluate_with_parameters(
        self,
        feature_matrix: pd.DataFrame | np.ndarray,
        parameters: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the Havelock equation for a given 7-element parameter vector."""
        (
            froude_number,
            length_displacement_ratio,
            prismatic_coefficient,
            beam_draught_ratio,
            longitudinal_center_of_buoyancy,
        ) = unpack_hydrodynamic_features(feature_matrix)

        return havelock_wave_resistance(
            froude_number,
            length_displacement_ratio,
            prismatic_coefficient,
            beam_draught_ratio,
            longitudinal_center_of_buoyancy,
            *parameters,
        )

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
                raw_prediction = self.evaluate_with_parameters(inputs, np.asarray(theta))
                return np.log(np.maximum(raw_prediction, 1e-12))

            fit_target = np.log(target_array)
        else:

            def objective_wrapper(
                inputs: pd.DataFrame | np.ndarray, *theta: float
            ) -> np.ndarray:
                return self.evaluate_with_parameters(inputs, np.asarray(theta))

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
            uncorrected_train_predictions = self.evaluate_with_parameters(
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

        raw_predictions = self.evaluate_with_parameters(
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

    print("=== Havelock Wave-Resistance Model (5-Fold GroupKFold) ===")
    print(f"Mean Unseen-Hull RMSE: {np.mean(fold_rmse_scores):.4f}")
    print(f"Mean Unseen-Hull MAPE: {np.mean(fold_mape_scores):.2%}")

    full_fit_model = HavelockPhysicsModel(fit_in_log_space=True).fit(
        feature_dataframe, target_series
    )
    print("\nCalibrated Full-Dataset Parameters:")
    for parameter_name, parameter_value in full_fit_model.get_named_parameters().items():
        print(f"  {parameter_name}: {parameter_value:.5f}")
    print(f"  duan_smearing_factor: {full_fit_model.smearing_factor_:.5f}")