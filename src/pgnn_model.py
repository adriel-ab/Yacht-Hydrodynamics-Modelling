"""Physics-Guided Neural Network (PgNN) for yacht residuary resistance (Curve 4)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    HULL_GEOMETRY_COLUMNS,
    HULL_GROUP_COLUMN,
    TARGET_COLUMN,
    extract_features_and_target,
    get_interior_froude_mask,
    load_yacht_hydrodynamics_data,
)
from src.extrapolation_regression import (  # noqa: E402
    select_best_interior_detrended_model,
)
from src.figures import (  # noqa: E402
    DEFAULT_FIGURES_DIRECTORY,
    build_froude_sweep_dataframe,
    plot_unseen_hull_resistance_comparison,
)
from src.model_selection import (  # noqa: E402
    load_selected_model_metadata,
    selected_model,
)
from src.phys_equations import (  # noqa: E402
    evaluate_havelock_from_features,
    unpack_hydrodynamic_features,
)
from src.phys_model import HavelockPhysicsModel  # noqa: E402


class PhysicsGuidedNeuralNetwork(BaseEstimator, RegressorMixin):
    """Physics-Guided Neural Network coupling Havelock wave theory with a residual MLP.

    Combines three physics-guided mechanisms:
    1. **Analytical Physics Backbone**: Calibrates the 7-parameter Havelock
       wave-resistance equation on the training split to capture the exponential
       wave-making resistance barrier near hull speed (Fr ~ 0.40).
    2. **Physics-Augmented Feature Representation**: Augments raw hull geometry
       and Froude number with wave-number scaling (1 / Fr^2) and the log-Havelock
       analytical prior before standardization.
    3. **Composite Physics-Guided Loss**: Optimizes a smooth two-layer ``tanh``
       residual network via L-BFGS-B against empirical log-resistance error, a
       hydrodynamic monotonicity penalty (d(R_R / Delta) / dFr >= 0), and a
       wave-barrier boundary anchor so out-of-distribution extrapolations remain
       anchored to Havelock wave scaling and strictly positive.

    Parameters
    ----------
    hidden_layer_sizes : tuple[int, int], optional
        Widths of the two ``tanh`` hidden layers in the residual network.
    monotonicity_penalty_weight : float, optional
        Weight on the hydrodynamic monotonicity violation penalty across Froude
        collocation pairs.
    boundary_anchor_weight : float, optional
        Weight anchoring residual corrections toward zero at low-speed and
        high-speed wave-barrier Froude boundaries.
    l2_regularization : float, optional
        L2 weight decay penalty on neural network connection weights.
    max_iterations : int, optional
        Maximum L-BFGS-B optimization iterations.
    use_smearing_correction : bool, optional
        If True, applies Duan's smearing factor when transforming log-space
        predictions back to physical residuary resistance units.
    random_state : int, optional
        Random seed for deterministic weight initialization.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, int] = (24, 12),
        monotonicity_penalty_weight: float = 2.0,
        boundary_anchor_weight: float = 0.05,
        l2_regularization: float = 1e-2,
        max_iterations: int = 600,
        use_smearing_correction: bool = True,
        random_state: int = 42,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.monotonicity_penalty_weight = monotonicity_penalty_weight
        self.boundary_anchor_weight = boundary_anchor_weight
        self.l2_regularization = l2_regularization
        self.max_iterations = max_iterations
        self.use_smearing_correction = use_smearing_correction
        self.random_state = random_state

    def _build_physics_augmented_features(
        self,
        feature_matrix: pd.DataFrame | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct physics-enriched inputs and log-Havelock prior predictions."""
        raw_feature_array = np.asarray(feature_matrix, dtype=float)
        (
            froude_number,
            _,
            _,
            _,
            _,
        ) = unpack_hydrodynamic_features(feature_matrix)

        wave_number_scaling = 1.0 / np.square(np.maximum(froude_number, 1e-4))
        raw_physics_resistance = evaluate_havelock_from_features(
            feature_matrix,
            self.physics_backbone_.calibrated_parameters_,
        )
        log_physics_prior = np.log(np.maximum(raw_physics_resistance, 1e-12))

        augmented_matrix = np.column_stack(
            [
                raw_feature_array,
                wave_number_scaling,
                log_physics_prior,
            ]
        )
        return augmented_matrix, log_physics_prior

    def _build_physics_collocation_sets(
        self,
        training_features: pd.DataFrame | np.ndarray,
        froude_step_delta: float = 0.005,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate Froude collocation grids for monotonicity and boundary physics loss."""
        feature_columns = [
            "longitudinal_center_of_buoyancy",
            "prismatic_coefficient",
            "length_displacement_ratio",
            "beam_draught_ratio",
            "length_beam_ratio",
            "froude_number",
        ]
        if isinstance(training_features, pd.DataFrame):
            training_df = training_features[feature_columns].copy()
        else:
            training_df = pd.DataFrame(training_features, columns=feature_columns)

        unique_training_hulls = training_df[HULL_GEOMETRY_COLUMNS].drop_duplicates()

        # 1. Monotonicity collocation pairs across the full Froude domain
        collocation_froude_grid = np.linspace(0.125, 0.445, 24)
        lower_rows: list[np.ndarray] = []
        upper_rows: list[np.ndarray] = []

        for hull_values in unique_training_hulls.to_numpy(dtype=float):
            repeated_hull = np.repeat(
                hull_values[None, :], len(collocation_froude_grid), axis=0
            )
            lower_rows.append(
                np.column_stack([repeated_hull, collocation_froude_grid])
            )
            upper_rows.append(
                np.column_stack(
                    [repeated_hull, collocation_froude_grid + froude_step_delta]
                )
            )

        lower_collocation_df = pd.DataFrame(
            np.vstack(lower_rows), columns=feature_columns
        )
        upper_collocation_df = pd.DataFrame(
            np.vstack(upper_rows), columns=feature_columns
        )

        lower_augmented, lower_log_prior = self._build_physics_augmented_features(
            lower_collocation_df
        )
        upper_augmented, upper_log_prior = self._build_physics_augmented_features(
            upper_collocation_df
        )
        physics_prior_diff = upper_log_prior - lower_log_prior

        # 2. Boundary anchor collocation points at low speed & wave-barrier wall
        boundary_froude_grid = np.array([0.125, 0.425, 0.450], dtype=float)
        boundary_rows: list[np.ndarray] = []
        for hull_values in unique_training_hulls.to_numpy(dtype=float):
            repeated_hull = np.repeat(
                hull_values[None, :], len(boundary_froude_grid), axis=0
            )
            boundary_rows.append(
                np.column_stack([repeated_hull, boundary_froude_grid])
            )

        boundary_df = pd.DataFrame(np.vstack(boundary_rows), columns=feature_columns)
        boundary_augmented, _ = self._build_physics_augmented_features(boundary_df)

        return (
            self.feature_scaler_.transform(lower_augmented),
            self.feature_scaler_.transform(upper_augmented),
            physics_prior_diff,
            self.feature_scaler_.transform(boundary_augmented),
            np.array([froude_step_delta], dtype=float),
        )

    def _unpack_weights(
        self,
        parameter_vector: np.ndarray,
        input_dimension: int,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        """Slice flat L-BFGS-B parameter vector into network weight matrices and biases."""
        first_hidden_width, second_hidden_width = self.hidden_layer_sizes

        size_w1 = input_dimension * first_hidden_width
        size_b1 = first_hidden_width
        size_w2 = first_hidden_width * second_hidden_width
        size_b2 = second_hidden_width
        size_w3 = second_hidden_width * 1

        cursor = 0
        weights_one = parameter_vector[cursor : cursor + size_w1].reshape(
            input_dimension, first_hidden_width
        )
        cursor += size_w1

        bias_one = parameter_vector[cursor : cursor + size_b1].reshape(
            1, first_hidden_width
        )
        cursor += size_b1

        weights_two = parameter_vector[cursor : cursor + size_w2].reshape(
            first_hidden_width, second_hidden_width
        )
        cursor += size_w2

        bias_two = parameter_vector[cursor : cursor + size_b2].reshape(
            1, second_hidden_width
        )
        cursor += size_b2

        weights_three = parameter_vector[cursor : cursor + size_w3].reshape(
            second_hidden_width, 1
        )
        cursor += size_w3

        bias_three = parameter_vector[cursor : cursor + 1].reshape(1, 1)

        return (
            weights_one,
            bias_one,
            weights_two,
            bias_two,
            weights_three,
            bias_three,
        )

    @staticmethod
    def _forward_pass(
        scaled_inputs: np.ndarray,
        weights_one: np.ndarray,
        bias_one: np.ndarray,
        weights_two: np.ndarray,
        bias_two: np.ndarray,
        weights_three: np.ndarray,
        bias_three: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute forward pass through the two-layer tanh residual network."""
        hidden_one = np.tanh(scaled_inputs @ weights_one + bias_one)
        hidden_two = np.tanh(hidden_one @ weights_two + bias_two)
        residual_output = (hidden_two @ weights_three + bias_three).ravel()
        return hidden_one, hidden_two, residual_output

    @staticmethod
    def _backward_pass(
        scaled_inputs: np.ndarray,
        hidden_one: np.ndarray,
        hidden_two: np.ndarray,
        upstream_gradient: np.ndarray,
        weights_two: np.ndarray,
        weights_three: np.ndarray,
    ) -> np.ndarray:
        """Backpropagate upstream output gradient into a flat parameter gradient vector."""
        grad_column = upstream_gradient[:, None]

        grad_weights_three = hidden_two.T @ grad_column
        grad_bias_three = np.sum(grad_column, axis=0, keepdims=True)

        grad_hidden_two = grad_column @ weights_three.T
        grad_pre_two = grad_hidden_two * (1.0 - np.square(hidden_two))

        grad_weights_two = hidden_one.T @ grad_pre_two
        grad_bias_two = np.sum(grad_pre_two, axis=0, keepdims=True)

        grad_hidden_one = grad_pre_two @ weights_two.T
        grad_pre_one = grad_hidden_one * (1.0 - np.square(hidden_one))

        grad_weights_one = scaled_inputs.T @ grad_pre_one
        grad_bias_one = np.sum(grad_pre_one, axis=0, keepdims=True)

        return np.concatenate(
            [
                grad_weights_one.ravel(),
                grad_bias_one.ravel(),
                grad_weights_two.ravel(),
                grad_bias_two.ravel(),
                grad_weights_three.ravel(),
                grad_bias_three.ravel(),
            ]
        )

    def fit(
        self,
        feature_matrix: pd.DataFrame | np.ndarray,
        target_values: pd.Series | np.ndarray,
    ) -> "PhysicsGuidedNeuralNetwork":
        """Calibrate the Havelock physics backbone and train the physics-guided residual NN."""
        target_array = np.asarray(target_values, dtype=float)
        if np.any(target_array <= 0.0):
            raise ValueError(
                "Target residuary resistance values must be strictly positive."
            )

        # Stage 1: Fit analytical Havelock wave-resistance model strictly on training data
        self.physics_backbone_ = HavelockPhysicsModel(fit_in_log_space=True)
        self.physics_backbone_.fit(feature_matrix, target_array)

        # Stage 2: Build physics-enriched features and standardize
        augmented_features, log_physics_prior = self._build_physics_augmented_features(
            feature_matrix
        )
        self.feature_scaler_ = StandardScaler()
        scaled_training_inputs = self.feature_scaler_.fit_transform(augmented_features)

        target_log_residuals = np.log(target_array) - log_physics_prior

        (
            scaled_lower_collocation,
            scaled_upper_collocation,
            physics_prior_diff,
            scaled_boundary_collocation,
            step_delta_array,
        ) = self._build_physics_collocation_sets(feature_matrix)
        froude_step_delta = float(step_delta_array[0])

        # Stage 3: Initialize network weights (Xavier/Glorot for tanh) and optimize composite loss
        rng = np.random.default_rng(self.random_state)
        input_dimension = scaled_training_inputs.shape[1]
        first_hidden_width, second_hidden_width = self.hidden_layer_sizes

        weights_one_init = rng.normal(
            0.0,
            np.sqrt(1.0 / input_dimension),
            size=(input_dimension, first_hidden_width),
        )
        bias_one_init = np.zeros(first_hidden_width, dtype=float)
        weights_two_init = rng.normal(
            0.0,
            np.sqrt(1.0 / first_hidden_width),
            size=(first_hidden_width, second_hidden_width),
        )
        bias_two_init = np.zeros(second_hidden_width, dtype=float)
        weights_three_init = np.zeros((second_hidden_width, 1), dtype=float)
        bias_three_init = np.zeros(1, dtype=float)

        initial_parameter_vector = np.concatenate(
            [
                weights_one_init.ravel(),
                bias_one_init.ravel(),
                weights_two_init.ravel(),
                bias_two_init.ravel(),
                weights_three_init.ravel(),
                bias_three_init.ravel(),
            ]
        )

        num_samples = float(len(target_array))
        num_collocation = float(len(scaled_lower_collocation))
        num_boundary = float(len(scaled_boundary_collocation))

        def composite_physics_loss_and_grad(
            parameter_vector: np.ndarray,
        ) -> tuple[float, np.ndarray]:
            (
                weights_one,
                bias_one,
                weights_two,
                bias_two,
                weights_three,
                bias_three,
            ) = self._unpack_weights(parameter_vector, input_dimension)

            # Term 1: Empirical log-space residual MSE
            hidden_one, hidden_two, predicted_residual = self._forward_pass(
                scaled_training_inputs,
                weights_one,
                bias_one,
                weights_two,
                bias_two,
                weights_three,
                bias_three,
            )
            prediction_error = predicted_residual - target_log_residuals
            data_loss = float(np.mean(np.square(prediction_error)))
            total_gradient = self._backward_pass(
                scaled_training_inputs,
                hidden_one,
                hidden_two,
                (2.0 / num_samples) * prediction_error,
                weights_two,
                weights_three,
            )

            # Term 2: Hydrodynamic monotonicity penalty (d(ln R_R) / dFr >= 0)
            if self.monotonicity_penalty_weight > 0.0:
                h1_low, h2_low, res_low = self._forward_pass(
                    scaled_lower_collocation,
                    weights_one,
                    bias_one,
                    weights_two,
                    bias_two,
                    weights_three,
                    bias_three,
                )
                h1_high, h2_high, res_high = self._forward_pass(
                    scaled_upper_collocation,
                    weights_one,
                    bias_one,
                    weights_two,
                    bias_two,
                    weights_three,
                    bias_three,
                )
                log_resistance_slope = (
                    physics_prior_diff + (res_high - res_low)
                ) / froude_step_delta
                monotonicity_violation = np.maximum(0.0, -log_resistance_slope)
                monotonicity_loss = float(
                    self.monotonicity_penalty_weight
                    * np.mean(np.square(monotonicity_violation))
                )

                slope_upstream = (
                    -2.0
                    * self.monotonicity_penalty_weight
                    * monotonicity_violation
                    / (num_collocation * froude_step_delta)
                )
                total_gradient += self._backward_pass(
                    scaled_upper_collocation,
                    h1_high,
                    h2_high,
                    slope_upstream,
                    weights_two,
                    weights_three,
                )
                total_gradient += self._backward_pass(
                    scaled_lower_collocation,
                    h1_low,
                    h2_low,
                    -slope_upstream,
                    weights_two,
                    weights_three,
                )
            else:
                monotonicity_loss = 0.0

            # Term 3: Wave-barrier boundary anchor penalty
            if self.boundary_anchor_weight > 0.0:
                h1_bnd, h2_bnd, res_bnd = self._forward_pass(
                    scaled_boundary_collocation,
                    weights_one,
                    bias_one,
                    weights_two,
                    bias_two,
                    weights_three,
                    bias_three,
                )
                boundary_loss = float(
                    self.boundary_anchor_weight * np.mean(np.square(res_bnd))
                )
                total_gradient += self._backward_pass(
                    scaled_boundary_collocation,
                    h1_bnd,
                    h2_bnd,
                    (2.0 * self.boundary_anchor_weight / num_boundary) * res_bnd,
                    weights_two,
                    weights_three,
                )
            else:
                boundary_loss = 0.0

            # Term 4: L2 weight regularization
            l2_loss = float(
                self.l2_regularization
                * (
                    np.sum(np.square(weights_one))
                    + np.sum(np.square(weights_two))
                    + np.sum(np.square(weights_three))
                )
            )
            l2_grad_vector = np.concatenate(
                [
                    (2.0 * self.l2_regularization * weights_one).ravel(),
                    np.zeros(first_hidden_width, dtype=float),
                    (2.0 * self.l2_regularization * weights_two).ravel(),
                    np.zeros(second_hidden_width, dtype=float),
                    (2.0 * self.l2_regularization * weights_three).ravel(),
                    np.zeros(1, dtype=float),
                ]
            )
            total_gradient += l2_grad_vector

            total_loss = data_loss + monotonicity_loss + boundary_loss + l2_loss
            return total_loss, total_gradient

        optimization_result = minimize(
            fun=composite_physics_loss_and_grad,
            x0=initial_parameter_vector,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iterations, "ftol": 1e-9},
        )
        self.optimized_weights_ = optimization_result.x
        self.training_loss_ = float(optimization_result.fun)

        if self.use_smearing_correction:
            uncorrected_train_predictions = self._predict_uncorrected(feature_matrix)
            final_log_residuals = np.log(target_array) - np.log(
                np.maximum(uncorrected_train_predictions, 1e-12)
            )
            self.smearing_factor_ = float(np.mean(np.exp(final_log_residuals)))
        else:
            self.smearing_factor_ = 1.0

        return self

    def _predict_uncorrected(
        self,
        feature_matrix: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Evaluate raw exp(ln R_phys + delta_NN) prior to Duan smearing adjustment."""
        augmented_features, log_physics_prior = self._build_physics_augmented_features(
            feature_matrix
        )
        scaled_inputs = self.feature_scaler_.transform(augmented_features)
        (
            weights_one,
            bias_one,
            weights_two,
            bias_two,
            weights_three,
            bias_three,
        ) = self._unpack_weights(self.optimized_weights_, scaled_inputs.shape[1])

        _, _, residual_correction = self._forward_pass(
            scaled_inputs,
            weights_one,
            bias_one,
            weights_two,
            bias_two,
            weights_three,
            bias_three,
        )
        return np.exp(log_physics_prior + residual_correction)

    def predict(self, feature_matrix: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict strictly positive residuary resistance via the fitted PgNN."""
        if not hasattr(self, "optimized_weights_"):
            raise RuntimeError(
                "PhysicsGuidedNeuralNetwork must be fitted before predict()."
            )

        raw_predictions = self._predict_uncorrected(feature_matrix)
        return self.smearing_factor_ * raw_predictions


def count_monotonicity_violations(
    estimator: BaseEstimator,
    test_hull_dataframe: pd.DataFrame,
) -> int:
    """Count held-out hulls where predicted resistance decreases as Fr increases."""
    violation_count = 0
    for _, hull_rows in test_hull_dataframe.groupby(HULL_GROUP_COLUMN):
        froude_sweep = build_froude_sweep_dataframe(hull_rows.iloc[0], num_grid_points=80)
        sweep_predictions = estimator.predict(froude_sweep)
        if np.any(np.diff(sweep_predictions) < -1e-6):
            violation_count += 1
    return violation_count


if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )
    interior_froude_mask = get_interior_froude_mask(yacht_dataframe)

    cached_metadata = load_selected_model_metadata(auto_run_if_missing=True)
    curve_three_winner_name = cached_metadata["winning_model_family"]
    base_curve_three_model = selected_model()

    outer_group_kfold = GroupKFold(n_splits=5)

    # Track 5-fold metrics for Curve 4 (Full 100% Fr) and Curve 4 Extrapolation (Middle Fr)
    pgnn_full_overall_rmse: list[float] = []
    pgnn_full_overall_mape: list[float] = []
    pgnn_full_interior_rmse: list[float] = []
    pgnn_full_interior_mape: list[float] = []
    pgnn_full_tail_rmse: list[float] = []
    pgnn_full_tail_mape: list[float] = []
    pgnn_full_monotonicity_violations = 0
    pgnn_full_non_positive_count = 0

    pgnn_extrap_overall_rmse: list[float] = []
    pgnn_extrap_overall_mape: list[float] = []
    pgnn_extrap_tail_rmse: list[float] = []
    pgnn_extrap_tail_mape: list[float] = []

    for fold_index, (train_indices, test_indices) in enumerate(
        outer_group_kfold.split(feature_dataframe, target_series, hull_group_series)
    ):
        print(
            f"[Outer Fold {fold_index + 1}/5] Training Curve 4 PgNN...",
            flush=True,
        )
        train_features = feature_dataframe.iloc[train_indices]
        train_targets = target_series.iloc[train_indices]
        test_features = feature_dataframe.iloc[test_indices]
        test_targets = target_series.iloc[test_indices]

        test_interior_mask = interior_froude_mask.iloc[test_indices].to_numpy()
        test_tail_mask = ~test_interior_mask

        # 1. Curve 4: Full-100% Fr Physics-Guided Neural Network
        pgnn_full_model = PhysicsGuidedNeuralNetwork(random_state=42 + fold_index)
        pgnn_full_model.fit(train_features, train_targets)
        full_predictions = pgnn_full_model.predict(test_features)

        pgnn_full_non_positive_count += int(np.sum(full_predictions <= 0.0))
        pgnn_full_monotonicity_violations += count_monotonicity_violations(
            pgnn_full_model, yacht_dataframe.iloc[test_indices]
        )

        pgnn_full_overall_rmse.append(
            root_mean_squared_error(test_targets, full_predictions)
        )
        pgnn_full_overall_mape.append(
            mean_absolute_percentage_error(test_targets, full_predictions)
        )
        pgnn_full_interior_rmse.append(
            root_mean_squared_error(
                test_targets.iloc[test_interior_mask],
                full_predictions[test_interior_mask],
            )
        )
        pgnn_full_interior_mape.append(
            mean_absolute_percentage_error(
                test_targets.iloc[test_interior_mask],
                full_predictions[test_interior_mask],
            )
        )
        pgnn_full_tail_rmse.append(
            root_mean_squared_error(
                test_targets.iloc[test_tail_mask],
                full_predictions[test_tail_mask],
            )
        )
        pgnn_full_tail_mape.append(
            mean_absolute_percentage_error(
                test_targets.iloc[test_tail_mask],
                full_predictions[test_tail_mask],
            )
        )

        # 2. Bonus Diagnostic: Curve 4 PgNN trained strictly on Middle-Fr slice (Curve 2 regime)
        train_interior_mask = interior_froude_mask.iloc[train_indices].to_numpy()
        restricted_train_indices = train_indices[train_interior_mask]

        pgnn_restricted_model = PhysicsGuidedNeuralNetwork(
            monotonicity_penalty_weight=3.0,
            boundary_anchor_weight=0.15,
            random_state=42 + fold_index,
        )
        pgnn_restricted_model.fit(
            feature_dataframe.iloc[restricted_train_indices],
            target_series.iloc[restricted_train_indices],
        )
        extrap_predictions = pgnn_restricted_model.predict(test_features)

        pgnn_extrap_overall_rmse.append(
            root_mean_squared_error(test_targets, extrap_predictions)
        )
        pgnn_extrap_overall_mape.append(
            mean_absolute_percentage_error(test_targets, extrap_predictions)
        )
        pgnn_extrap_tail_rmse.append(
            root_mean_squared_error(
                test_targets.iloc[test_tail_mask],
                extrap_predictions[test_tail_mask],
            )
        )
        pgnn_extrap_tail_mape.append(
            mean_absolute_percentage_error(
                test_targets.iloc[test_tail_mask],
                extrap_predictions[test_tail_mask],
            )
        )

    print("\n=== Curve 4: Physics-Guided Neural Network (5-Fold GroupKFold) ===")
    print(
        f"Overall Unseen-Hull (100% Fr) -> RMSE: {np.mean(pgnn_full_overall_rmse):.4f} | "
        f"MAPE: {np.mean(pgnn_full_overall_mape):.2%}"
    )
    print(
        f"Interior Fr Regime            -> RMSE: {np.mean(pgnn_full_interior_rmse):.4f} | "
        f"MAPE: {np.mean(pgnn_full_interior_mape):.2%}"
    )
    print(
        f"Tail Fr Regime                -> RMSE: {np.mean(pgnn_full_tail_rmse):.4f} | "
        f"MAPE: {np.mean(pgnn_full_tail_mape):.2%}"
    )
    print(
        f"Non-Positive Drag Predictions (<= 0): "
        f"{pgnn_full_non_positive_count} / {len(yacht_dataframe)}"
    )
    print(
        f"Held-Out Hulls with Monotonicity Violations: "
        f"{pgnn_full_monotonicity_violations} / {yacht_dataframe[HULL_GROUP_COLUMN].nunique()}"
    )
    print(
        f"[Middle-Fr Extrapolation Check] Overall RMSE: {np.mean(pgnn_extrap_overall_rmse):.4f} "
        f"(MAPE: {np.mean(pgnn_extrap_overall_mape):.2%}) | "
        f"Tail RMSE: {np.mean(pgnn_extrap_tail_rmse):.4f} "
        f"(MAPE: {np.mean(pgnn_extrap_tail_mape):.2%})"
    )

    # Generate the final 4-Curve comparison figure on Fold 0's held-out test hull
    first_train_indices, first_test_indices = next(
        outer_group_kfold.split(feature_dataframe, target_series, hull_group_series)
    )
    first_train_interior_indices = first_train_indices[
        interior_froude_mask.iloc[first_train_indices].to_numpy()
    ]

    curve_one_model = HavelockPhysicsModel(fit_in_log_space=True).fit(
        feature_dataframe.iloc[first_train_indices],
        target_series.iloc[first_train_indices],
    )
    curve_two_model, curve_two_winner, _ = select_best_interior_detrended_model(
        interior_features=feature_dataframe.iloc[first_train_interior_indices],
        interior_targets=target_series.iloc[first_train_interior_indices],
        interior_hull_groups=hull_group_series.iloc[first_train_interior_indices],
    )
    curve_three_model = clone(base_curve_three_model).fit(
        feature_dataframe.iloc[first_train_indices],
        target_series.iloc[first_train_indices],
    )
    curve_four_model = PhysicsGuidedNeuralNetwork(random_state=42).fit(
        feature_dataframe.iloc[first_train_indices],
        target_series.iloc[first_train_indices],
    )

    held_out_dataframe = yacht_dataframe.iloc[first_test_indices]
    selected_hull_id = int(held_out_dataframe[HULL_GROUP_COLUMN].iloc[0])
    single_hull_dataframe = held_out_dataframe[
        held_out_dataframe[HULL_GROUP_COLUMN] == selected_hull_id
    ].copy()

    froude_sweep = build_froude_sweep_dataframe(single_hull_dataframe.iloc[0])

    plot_unseen_hull_resistance_comparison(
        held_out_hull_dataframe=single_hull_dataframe,
        froude_sweep_dataframe=froude_sweep,
        curve_predictions={
            "Curve 1: Havelock Physics Model (100% Fr)": curve_one_model.predict(
                froude_sweep
            ),
            f"Curve 2: {curve_two_winner} (Middle Fr)": curve_two_model.predict(
                froude_sweep
            ),
            f"Curve 3: {curve_three_winner_name} (100% Fr)": curve_three_model.predict(
                froude_sweep
            ),
            "Curve 4: Physics-Guided Neural Network (100% Fr)": curve_four_model.predict(
                froude_sweep
            ),
        },
        output_path=DEFAULT_FIGURES_DIRECTORY / "resistance_comparison_all_4_curves.png",
        show_plot=True,
    )