"""Fast Curve 3 evaluation using the cached model from model_selection.py."""

import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    extract_features_and_target,
    get_interior_froude_mask,
    load_yacht_hydrodynamics_data,
)
from src.model_selection import (  # noqa: E402
    load_selected_model_metadata,
    selected_model,
)

if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )
    interior_froude_mask = get_interior_froude_mask(yacht_dataframe)

    cached_metadata = load_selected_model_metadata(auto_run_if_missing=True)
    cached_winner_name = cached_metadata["winning_model_family"]
    cached_winner_params = cached_metadata["winning_parameters"]
    base_curve_three_estimator = selected_model()

    outer_group_kfold = GroupKFold(n_splits=5)

    overall_rmse_list: list[float] = []
    overall_mape_list: list[float] = []
    interior_rmse_list: list[float] = []
    interior_mape_list: list[float] = []
    tail_rmse_list: list[float] = []
    tail_mape_list: list[float] = []
    negative_prediction_count = 0

    for train_indices, test_indices in outer_group_kfold.split(
        feature_dataframe, target_series, hull_group_series
    ):
        fold_curve_three_model = clone(base_curve_three_estimator)
        fold_curve_three_model.fit(
            feature_dataframe.iloc[train_indices],
            target_series.iloc[train_indices],
        )

        test_features = feature_dataframe.iloc[test_indices]
        test_targets = target_series.iloc[test_indices]
        test_predictions = fold_curve_three_model.predict(test_features)

        negative_prediction_count += int(np.sum(test_predictions <= 0.0))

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

    print("=== Curve 3: Cached Full-Fr Uninformed ML Model (5-Fold GroupKFold) ===")
    print(f"Loaded Cached Winner : {cached_winner_name}")
    print(f"Cached Hyperparams   : {cached_winner_params}")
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
        f"Unphysical Non-Positive Drag Predictions (<= 0): "
        f"{negative_prediction_count} / {len(yacht_dataframe)}"
    )