"""Restricted-Froude detrended residual regression model (Curve 2)."""

import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    EXPECTED_COLUMN_NAMES,
    HULL_GROUP_COLUMN,
    TARGET_COLUMN,
    extract_features_and_target,
    get_interior_froude_mask,
    load_yacht_hydrodynamics_data,
)
from src.figures import (  # noqa: E402
    DEFAULT_FIGURES_DIRECTORY,
    build_froude_sweep_dataframe,
    plot_unseen_hull_resistance_comparison,
)
from src.phys_model import HavelockPhysicsModel  # noqa: E402

ResidualLearnerType = Literal["svr", "dtr", "mlp"]


class LogDetrendedResidualRegressor(BaseEstimator, RegressorMixin):
    """Two-stage statistical regressor for smooth velocity extrapolation (Curve 2).

    Stage 1 fits a Ridge linear trend in log-resistance space so global
    extrapolation follows a smooth exponential curve in Froude number without
    injecting analytical hydrodynamics equations. Stage 2 trains a non-linear
    regressor on the log-space residuals to capture local curvature inside the
    training Froude window while decaying smoothly back to the global trend in
    the unseen tails.

    Parameters
    ----------
    residual_learner : {'svr', 'dtr', 'mlp'}, optional
        Non-linear estimator used to model local log-space residuals.
    ridge_alpha : float, optional
        L2 regularization strength for the Stage 1 log-linear trend model.
    svr_c : float, optional
        Regularization parameter C when ``residual_learner='svr'``.
    svr_epsilon : float, optional
        Epsilon-insensitive tube width when ``residual_learner='svr'``.
    tree_max_depth : int, optional
        Maximum tree depth when ``residual_learner='dtr'``.
    mlp_hidden_layers : tuple[int, ...], optional
        Hidden layer widths when ``residual_learner='mlp'``.
    use_smearing_correction : bool, optional
        If True, applies Duan's smearing factor when exponentiating log-space
        predictions back to physical residuary resistance units.
    random_state : int, optional
        Random seed for deterministic tree and neural network initialization.
    """

    def __init__(
        self,
        residual_learner: ResidualLearnerType = "svr",
        ridge_alpha: float = 1.0,
        svr_c: float = 5.0,
        svr_epsilon: float = 0.01,
        tree_max_depth: int = 4,
        mlp_hidden_layers: tuple[int, ...] = (32, 16),
        use_smearing_correction: bool = True,
        random_state: int = 42,
    ) -> None:
        self.residual_learner = residual_learner
        self.ridge_alpha = ridge_alpha
        self.svr_c = svr_c
        self.svr_epsilon = svr_epsilon
        self.tree_max_depth = tree_max_depth
        self.mlp_hidden_layers = mlp_hidden_layers
        self.use_smearing_correction = use_smearing_correction
        self.random_state = random_state

    def _build_residual_estimator(self) -> BaseEstimator:
        """Instantiate the Stage 2 non-linear residual estimator."""
        if self.residual_learner == "svr":
            return SVR(
                kernel="rbf",
                C=self.svr_c,
                epsilon=self.svr_epsilon,
                gamma="scale",
            )
        if self.residual_learner == "dtr":
            return DecisionTreeRegressor(
                max_depth=self.tree_max_depth,
                min_samples_leaf=4,
                random_state=self.random_state,
            )
        if self.residual_learner == "mlp":
            return MLPRegressor(
                hidden_layer_sizes=self.mlp_hidden_layers,
                activation="relu",
                solver="adam",
                alpha=1e-2,
                max_iter=2500,
                random_state=self.random_state,
            )
        raise ValueError(
            f"Unsupported residual_learner '{self.residual_learner}'. "
            "Expected 'svr', 'dtr', or 'mlp'."
        )

    def fit(
        self,
        feature_matrix: pd.DataFrame | np.ndarray,
        target_values: pd.Series | np.ndarray,
    ) -> "LogDetrendedResidualRegressor":
        """Fit scaler, Stage 1 log-linear trend, and Stage 2 residual learner."""
        feature_array = np.asarray(feature_matrix, dtype=float)
        target_array = np.asarray(target_values, dtype=float)

        if np.any(target_array <= 0.0):
            raise ValueError("Target residuary resistance values must be strictly positive.")

        log_target_values = np.log(target_array)

        self.feature_scaler_ = StandardScaler()
        scaled_features = self.feature_scaler_.fit_transform(feature_array)

        self.trend_regressor_ = Ridge(alpha=self.ridge_alpha)
        self.trend_regressor_.fit(scaled_features, log_target_values)

        log_trend_predictions = self.trend_regressor_.predict(scaled_features)
        log_trend_residuals = log_target_values - log_trend_predictions

        self.residual_regressor_ = self._build_residual_estimator()
        self.residual_regressor_.fit(scaled_features, log_trend_residuals)

        combined_log_predictions = (
            log_trend_predictions + self.residual_regressor_.predict(scaled_features)
        )
        final_log_residuals = log_target_values - combined_log_predictions

        if self.use_smearing_correction:
            self.smearing_factor_ = float(np.mean(np.exp(final_log_residuals)))
        else:
            self.smearing_factor_ = 1.0

        return self

    def predict(self, feature_matrix: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict physical residuary resistance across interpolation and tail regimes."""
        if not hasattr(self, "residual_regressor_"):
            raise RuntimeError(
                "LogDetrendedResidualRegressor must be fitted before predict()."
            )

        feature_array = np.asarray(feature_matrix, dtype=float)
        scaled_features = self.feature_scaler_.transform(feature_array)

        combined_log_predictions = self.trend_regressor_.predict(
            scaled_features
        ) + self.residual_regressor_.predict(scaled_features)

        return self.smearing_factor_ * np.exp(combined_log_predictions)


def select_best_interior_detrended_model(
    interior_features: pd.DataFrame,
    interior_targets: pd.Series,
    interior_hull_groups: pd.Series,
    inner_splits: int = 4,
) -> tuple[LogDetrendedResidualRegressor, str, dict[str, float]]:
    """Select the most accurate Curve 2 candidate strictly within the interior Fr slice.

    Performs hull-grouped cross-validation exclusively on the middle-50% Froude
    training data so tail extrapolation remains strictly blind during model selection.

    Parameters
    ----------
    interior_features : pd.DataFrame
        Training features restricted to the central Froude slice.
    interior_targets : pd.Series
        Training targets restricted to the central Froude slice.
    interior_hull_groups : pd.Series
        Hull group identifiers aligned with ``interior_features``.
    inner_splits : int, optional
        Number of inner GroupKFold splits across training hulls.

    Returns
    -------
    tuple[LogDetrendedResidualRegressor, str, dict[str, float]]
        ``(fitted_best_model, winning_label, candidate_cv_rmse_map)``.
    """
    candidate_models: dict[str, LogDetrendedResidualRegressor] = {
        "Log-Linear + RBF SVR": LogDetrendedResidualRegressor(
            residual_learner="svr", ridge_alpha=1.0, svr_c=5.0, svr_epsilon=0.01
        ),
        "Log-Linear + Decision Tree": LogDetrendedResidualRegressor(
            residual_learner="dtr", ridge_alpha=1.0, tree_max_depth=4
        ),
        "Log-Linear + MLP": LogDetrendedResidualRegressor(
            residual_learner="mlp", ridge_alpha=1.0, mlp_hidden_layers=(32, 16)
        ),
    }

    inner_group_kfold = GroupKFold(n_splits=inner_splits)
    candidate_rmse_scores: dict[str, float] = {}

    for candidate_name, candidate_estimator in candidate_models.items():
        fold_errors: list[float] = []
        for inner_train_idx, inner_val_idx in inner_group_kfold.split(
            interior_features, interior_targets, interior_hull_groups
        ):
            fold_model = clone(candidate_estimator)
            fold_model.fit(
                interior_features.iloc[inner_train_idx],
                interior_targets.iloc[inner_train_idx],
            )
            validation_predictions = fold_model.predict(
                interior_features.iloc[inner_val_idx]
            )
            fold_errors.append(
                root_mean_squared_error(
                    interior_targets.iloc[inner_val_idx], validation_predictions
                )
            )
        candidate_rmse_scores[candidate_name] = float(np.mean(fold_errors))

    winning_candidate_name = min(
        candidate_rmse_scores, key=candidate_rmse_scores.get  # type: ignore[arg-type]
    )
    winning_model = clone(candidate_models[winning_candidate_name])
    winning_model.fit(interior_features, interior_targets)

    return winning_model, winning_candidate_name, candidate_rmse_scores


if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )
    interior_froude_mask = get_interior_froude_mask(yacht_dataframe)

    outer_group_kfold = GroupKFold(n_splits=5)

    overall_rmse_list: list[float] = []
    overall_mape_list: list[float] = []
    interior_rmse_list: list[float] = []
    interior_mape_list: list[float] = []
    tail_rmse_list: list[float] = []
    tail_mape_list: list[float] = []
    selected_winners: list[str] = []

    for train_indices, test_indices in outer_group_kfold.split(
        feature_dataframe, target_series, hull_group_series
    ):
        train_interior_mask = interior_froude_mask.iloc[train_indices].to_numpy()
        restricted_train_indices = train_indices[train_interior_mask]

        curve_two_model, winner_name, _ = select_best_interior_detrended_model(
            interior_features=feature_dataframe.iloc[restricted_train_indices],
            interior_targets=target_series.iloc[restricted_train_indices],
            interior_hull_groups=hull_group_series.iloc[restricted_train_indices],
        )
        selected_winners.append(winner_name)

        test_features = feature_dataframe.iloc[test_indices]
        test_targets = target_series.iloc[test_indices]
        test_predictions = curve_two_model.predict(test_features)

        test_interior_mask = interior_froude_mask.iloc[test_indices].to_numpy()
        test_tail_mask = ~test_interior_mask

        overall_rmse_list.append(root_mean_squared_error(test_targets, test_predictions))
        overall_mape_list.append(
            mean_absolute_percentage_error(test_targets, test_predictions)
        )
        interior_rmse_list.append(
            root_mean_squared_error(
                test_targets.iloc[test_interior_mask],
                test_predictions[test_interior_mask],
            )
        )
        interior_mape_list.append(
            mean_absolute_percentage_error(
                test_targets.iloc[test_interior_mask],
                test_predictions[test_interior_mask],
            )
        )
        tail_rmse_list.append(
            root_mean_squared_error(
                test_targets.iloc[test_tail_mask],
                test_predictions[test_tail_mask],
            )
        )
        tail_mape_list.append(
            mean_absolute_percentage_error(
                test_targets.iloc[test_tail_mask],
                test_predictions[test_tail_mask],
            )
        )

    print("=== Curve 2: Restricted-Fr Detrended Residual Model (5-Fold GroupKFold) ===")
    print(f"Inner-CV Selected Models Across Folds: {selected_winners}")
    print(
        f"Overall Unseen-Hull  -> RMSE: {np.mean(overall_rmse_list):.4f} | "
        f"MAPE: {np.mean(overall_mape_list):.2%}"
    )
    print(
        f"Interior Fr Regime   -> RMSE: {np.mean(interior_rmse_list):.4f} | "
        f"MAPE: {np.mean(interior_mape_list):.2%}"
    )
    print(
        f"Extrapolated Tails   -> RMSE: {np.mean(tail_rmse_list):.4f} | "
        f"MAPE: {np.mean(tail_mape_list):.2%}"
    )

    # Preview Curve 1 vs. Curve 2 together on Fold 0's held-out test hull
    first_train_idx, first_test_idx = next(
        outer_group_kfold.split(feature_dataframe, target_series, hull_group_series)
    )
    first_train_interior_idx = first_train_idx[
        interior_froude_mask.iloc[first_train_idx].to_numpy()
    ]

    curve_one_preview = HavelockPhysicsModel(fit_in_log_space=True).fit(
        feature_dataframe.iloc[first_train_idx],
        target_series.iloc[first_train_idx],
    )
    curve_two_preview, preview_winner_name, _ = select_best_interior_detrended_model(
        interior_features=feature_dataframe.iloc[first_train_interior_idx],
        interior_targets=target_series.iloc[first_train_interior_idx],
        interior_hull_groups=hull_group_series.iloc[first_train_interior_idx],
    )

    held_out_dataframe = yacht_dataframe.iloc[first_test_idx]
    selected_hull_id = int(held_out_dataframe[HULL_GROUP_COLUMN].iloc[0])
    single_hull_dataframe = held_out_dataframe[
        held_out_dataframe[HULL_GROUP_COLUMN] == selected_hull_id
    ].copy()

    froude_sweep = build_froude_sweep_dataframe(single_hull_dataframe.iloc[0])
    preview_output_path = DEFAULT_FIGURES_DIRECTORY / "resistance_comparison_curves1_2.png"

    plot_unseen_hull_resistance_comparison(
        held_out_hull_dataframe=single_hull_dataframe,
        froude_sweep_dataframe=froude_sweep,
        curve_predictions={
            "Curve 1: Havelock Physics Model (100% Fr)": curve_one_preview.predict(
                froude_sweep
            ),
            f"Curve 2: {preview_winner_name} (Middle Fr)": curve_two_preview.predict(
                froude_sweep
            ),
        },
        output_path=preview_output_path,
        show_plot=True,
    )