"""Full-Froude uninformed regression benchmark and model selector (Curve 3)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    HULL_GROUP_COLUMN,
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
from src.phys_model import HavelockPhysicsModel  # noqa: E402


def build_candidate_full_regressors(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Instantiate smooth uninformed regression candidates for 100% Froude training.

    All candidates produce continuous predictions across Froude number and
    encapsulate feature scaling inside Pipelines to prevent fold leakage.

    Parameters
    ----------
    random_state : int, optional
        Random seed for deterministic neural network initialization.

    Returns
    -------
    dict[str, BaseEstimator]
        Mapping from human-readable regressor name to unfitted estimator.
    """
    return {
        "Polynomial Ridge (Degree 3)": Pipeline(
            steps=[
                ("polynomial", PolynomialFeatures(degree=3, include_bias=False)),
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=10.0)),
            ]
        ),
        "RBF SVR": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("regressor", SVR(kernel="rbf", C=100.0, gamma=0.05, epsilon=0.1)),
            ]
        ),
        "MLP Neural Network": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        activation="tanh",
                        solver="lbfgs",
                        alpha=0.5,
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def select_best_full_froude_regressor(
    training_features: pd.DataFrame,
    training_targets: pd.Series,
    training_hull_groups: pd.Series,
    inner_splits: int = 4,
    random_state: int = 42,
) -> tuple[BaseEstimator, str, dict[str, float]]:
    """Select and refit the top uninformed regressor across full 100% Froude data.

    Uses inner hull-grouped cross-validation strictly within the training split
    so held-out test hulls remain completely unseen during model selection.

    Parameters
    ----------
    training_features : pd.DataFrame
        Training predictors covering all 14 Froude steps per training hull.
    training_targets : pd.Series
        Corresponding residuary resistance target values.
    training_hull_groups : pd.Series
        Hull group identifiers aligned with ``training_features``.
    inner_splits : int, optional
        Number of inner GroupKFold splits across training hulls.
    random_state : int, optional
        Random seed forwarded to candidate estimators.

    Returns
    -------
    tuple[BaseEstimator, str, dict[str, float]]
        ``(fitted_best_model, winning_label, candidate_cv_rmse_map)``.
    """
    candidate_estimators = build_candidate_full_regressors(random_state=random_state)
    inner_group_kfold = GroupKFold(n_splits=inner_splits)
    candidate_rmse_scores: dict[str, float] = {}

    for candidate_name, candidate_estimator in candidate_estimators.items():
        fold_errors: list[float] = []
        for inner_train_indices, inner_validation_indices in inner_group_kfold.split(
            training_features, training_targets, training_hull_groups
        ):
            fold_model = clone(candidate_estimator)
            fold_model.fit(
                training_features.iloc[inner_train_indices],
                training_targets.iloc[inner_train_indices],
            )
            validation_predictions = fold_model.predict(
                training_features.iloc[inner_validation_indices]
            )
            fold_errors.append(
                root_mean_squared_error(
                    training_targets.iloc[inner_validation_indices],
                    validation_predictions,
                )
            )
        candidate_rmse_scores[candidate_name] = float(np.mean(fold_errors))

    winning_candidate_name = min(
        candidate_rmse_scores, key=candidate_rmse_scores.get  # type: ignore[arg-type]
    )
    winning_model = clone(candidate_estimators[winning_candidate_name])
    winning_model.fit(training_features, training_targets)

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
    negative_prediction_count = 0
    selected_winners: list[str] = []
    fold_zero_candidate_scores: dict[str, float] = {}

    for fold_index, (train_indices, test_indices) in enumerate(
        outer_group_kfold.split(feature_dataframe, target_series, hull_group_series)
    ):
        curve_three_model, winner_name, candidate_scores = (
            select_best_full_froude_regressor(
                training_features=feature_dataframe.iloc[train_indices],
                training_targets=target_series.iloc[train_indices],
                training_hull_groups=hull_group_series.iloc[train_indices],
            )
        )
        if fold_index == 0:
            fold_zero_candidate_scores = candidate_scores

        selected_winners.append(winner_name)

        test_features = feature_dataframe.iloc[test_indices]
        test_targets = target_series.iloc[test_indices]
        test_predictions = curve_three_model.predict(test_features)

        negative_prediction_count += int(np.sum(test_predictions < 0.0))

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

    print("=== Curve 3: Full-Fr Uninformed ML Model (5-Fold GroupKFold) ===")
    print("Fold 0 Inner-CV Candidate RMSEs:")
    for candidate_label, cv_rmse in fold_zero_candidate_scores.items():
        print(f"  {candidate_label}: {cv_rmse:.4f}")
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
        f"Tail Fr Regime       -> RMSE: {np.mean(tail_rmse_list):.4f} | "
        f"MAPE: {np.mean(tail_mape_list):.2%}"
    )
    print(
        f"Unphysical Negative Drag Predictions (< 0): "
        f"{negative_prediction_count} / {len(yacht_dataframe)}"
    )

    # Preview Curves 1, 2, and 3 together on Fold 0's held-out test hull
    first_train_indices, first_test_indices = next(
        outer_group_kfold.split(feature_dataframe, target_series, hull_group_series)
    )
    first_train_interior_indices = first_train_indices[
        interior_froude_mask.iloc[first_train_indices].to_numpy()
    ]

    curve_one_preview = HavelockPhysicsModel(fit_in_log_space=True).fit(
        feature_dataframe.iloc[first_train_indices],
        target_series.iloc[first_train_indices],
    )
    curve_two_preview, curve_two_winner, _ = select_best_interior_detrended_model(
        interior_features=feature_dataframe.iloc[first_train_interior_indices],
        interior_targets=target_series.iloc[first_train_interior_indices],
        interior_hull_groups=hull_group_series.iloc[first_train_interior_indices],
    )
    curve_three_preview, curve_three_winner, _ = select_best_full_froude_regressor(
        training_features=feature_dataframe.iloc[first_train_indices],
        training_targets=target_series.iloc[first_train_indices],
        training_hull_groups=hull_group_series.iloc[first_train_indices],
    )

    held_out_dataframe = yacht_dataframe.iloc[first_test_indices]
    selected_hull_id = int(held_out_dataframe[HULL_GROUP_COLUMN].iloc[0])
    single_hull_dataframe = held_out_dataframe[
        held_out_dataframe[HULL_GROUP_COLUMN] == selected_hull_id
    ].copy()

    froude_sweep = build_froude_sweep_dataframe(single_hull_dataframe.iloc[0])
    preview_output_path = (
        DEFAULT_FIGURES_DIRECTORY / "resistance_comparison_curves1_2_3.png"
    )

    plot_unseen_hull_resistance_comparison(
        held_out_hull_dataframe=single_hull_dataframe,
        froude_sweep_dataframe=froude_sweep,
        curve_predictions={
            "Curve 1: Havelock Physics Model (100% Fr)": curve_one_preview.predict(
                froude_sweep
            ),
            f"Curve 2: {curve_two_winner} (Middle Fr)": curve_two_preview.predict(
                froude_sweep
            ),
            f"Curve 3: {curve_three_winner} (100% Fr)": curve_three_preview.predict(
                froude_sweep
            ),
        },
        output_path=preview_output_path,
        show_plot=True,
    )