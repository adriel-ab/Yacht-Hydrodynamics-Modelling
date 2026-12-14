"""Final 4-curve benchmark, MMA3001 proportional scoring, and caching for the optimal model."""

import json
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    extract_features_and_target,
    get_interior_froude_mask,
    load_yacht_hydrodynamics_data,
)
from src.extrapolation_regression import (  # noqa: E402
    LogDetrendedResidualRegressor,
    select_best_interior_detrended_model,
)
from src.model_selection import (  # noqa: E402
    MAE_SCORE_WEIGHT,
    R_SQUARED_SCORE_WEIGHT,
    RMSE_SCORE_WEIGHT,
    TIME_SCORE_WEIGHT,
    _sanitize_for_json,
    calculate_proportional_points,
    instantiate_configured_estimator,
    load_selected_model_metadata,
    selected_model,
)
from src.pgnn_model import PhysicsGuidedNeuralNetwork  # noqa: E402
from src.phys_model import HavelockPhysicsModel  # noqa: E402

DEFAULT_OPTIMAL_MODEL_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "optimal_model.json"
)


@dataclass
class FinalModelEvaluationResult:
    """Stores 5-fold unseen-hull metrics, regime errors, runtime, and proportional score."""

    curve_identifier: str
    model_name: str
    training_regime: str
    estimator_config: dict[str, Any]
    root_mean_squared_error: float
    mean_absolute_error: float
    r_squared_value: float
    mean_absolute_percentage_error_value: float
    interior_root_mean_squared_error: float
    tail_root_mean_squared_error: float
    mean_fold_training_time_seconds: float
    rmse_points: float = 0.0
    mae_points: float = 0.0
    r_squared_points: float = 0.0
    time_points: float = 0.0
    total_score_percentage: float = 0.0


def instantiate_final_estimator(
    curve_identifier: str,
    estimator_config: dict[str, Any],
    random_state: int = 42,
) -> BaseEstimator:
    """Reconstruct an unfitted estimator from cached Curve 1–4 configuration metadata."""
    normalized_config = dict(estimator_config)

    if curve_identifier == "Curve 1":
        return HavelockPhysicsModel(**normalized_config)

    if curve_identifier == "Curve 2":
        if "mlp_hidden_layers" in normalized_config and isinstance(
            normalized_config["mlp_hidden_layers"], list
        ):
            normalized_config["mlp_hidden_layers"] = tuple(
                normalized_config["mlp_hidden_layers"]
            )
        return LogDetrendedResidualRegressor(**normalized_config)

    if curve_identifier == "Curve 3":
        return instantiate_configured_estimator(
            model_family_name=normalized_config["winning_model_family"],
            parameters=normalized_config["winning_parameters"],
            random_state=int(normalized_config.get("random_state", random_state)),
        )

    if curve_identifier == "Curve 4":
        if "hidden_layer_sizes" in normalized_config and isinstance(
            normalized_config["hidden_layer_sizes"], list
        ):
            normalized_config["hidden_layer_sizes"] = tuple(
                normalized_config["hidden_layer_sizes"]
            )
        return PhysicsGuidedNeuralNetwork(**normalized_config)

    raise ValueError(f"Unsupported curve identifier: '{curve_identifier}'.")


def evaluate_and_cache_optimal_model(
    feature_dataframe: pd.DataFrame,
    target_series: pd.Series,
    hull_group_series: pd.Series,
    interior_froude_mask: pd.Series,
    cache_path: str | Path = DEFAULT_OPTIMAL_MODEL_CACHE_PATH,
    outer_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> tuple[list[FinalModelEvaluationResult], str, np.ndarray, np.ndarray]:
    """Benchmark Curves 1–4 across identical 5-fold GroupKFold splits and cache the winner."""
    curve_three_metadata = load_selected_model_metadata(auto_run_if_missing=True)
    curve_three_winner_name = curve_three_metadata["winning_model_family"]
    base_curve_three_estimator = selected_model()

    outer_group_kfold = GroupKFold(n_splits=outer_splits)
    outer_splits_list = list(
        outer_group_kfold.split(feature_dataframe, target_series, hull_group_series)
    )

    num_samples = len(target_series)
    oof_predictions_by_curve: dict[str, np.ndarray] = {
        "Curve 1": np.zeros(num_samples, dtype=float),
        "Curve 2": np.zeros(num_samples, dtype=float),
        "Curve 3": np.zeros(num_samples, dtype=float),
        "Curve 4": np.zeros(num_samples, dtype=float),
    }
    fold_durations_by_curve: dict[str, list[float]] = {
        "Curve 1": [],
        "Curve 2": [],
        "Curve 3": [],
        "Curve 4": [],
    }
    curve_two_fold_winners: list[str] = []
    curve_two_last_estimator: LogDetrendedResidualRegressor | None = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for fold_index, (train_indices, test_indices) in enumerate(
            outer_splits_list, start=1
        ):
            if verbose:
                print(
                    f"[Outer Fold {fold_index}/{outer_splits}] "
                    "Evaluating Curves 1, 2, 3, and 4 on unseen hulls...",
                    flush=True,
                )

            training_features = feature_dataframe.iloc[train_indices]
            training_targets = target_series.iloc[train_indices]
            validation_features = feature_dataframe.iloc[test_indices]

            # Curve 1: Analytical Havelock Physics Model (100% Fr)
            curve_one_estimator = HavelockPhysicsModel(fit_in_log_space=True)
            start_time = time.perf_counter()
            curve_one_estimator.fit(training_features, training_targets)
            fold_durations_by_curve["Curve 1"].append(time.perf_counter() - start_time)
            oof_predictions_by_curve["Curve 1"][test_indices] = np.asarray(
                curve_one_estimator.predict(validation_features), dtype=float
            )

            # Curve 2: Restricted Middle-Fr Detrended Residual Model (Extrapolation)
            train_interior_mask = interior_froude_mask.iloc[train_indices].to_numpy()
            restricted_train_indices = train_indices[train_interior_mask]
            start_time = time.perf_counter()
            curve_two_estimator, curve_two_winner, _ = (
                select_best_interior_detrended_model(
                    interior_features=feature_dataframe.iloc[restricted_train_indices],
                    interior_targets=target_series.iloc[restricted_train_indices],
                    interior_hull_groups=hull_group_series.iloc[
                        restricted_train_indices
                    ],
                )
            )
            fold_durations_by_curve["Curve 2"].append(time.perf_counter() - start_time)
            curve_two_fold_winners.append(curve_two_winner)
            curve_two_last_estimator = curve_two_estimator
            oof_predictions_by_curve["Curve 2"][test_indices] = np.asarray(
                curve_two_estimator.predict(validation_features), dtype=float
            )

            # Curve 3: Cached Full-Fr Uninformed ML Winner (100% Fr)
            curve_three_estimator = clone(base_curve_three_estimator)
            start_time = time.perf_counter()
            curve_three_estimator.fit(training_features, training_targets)
            fold_durations_by_curve["Curve 3"].append(time.perf_counter() - start_time)
            oof_predictions_by_curve["Curve 3"][test_indices] = np.asarray(
                curve_three_estimator.predict(validation_features), dtype=float
            )

            # Curve 4: Physics-Guided Neural Network (100% Fr)
            curve_four_estimator = PhysicsGuidedNeuralNetwork(
                random_state=random_state + fold_index - 1
            )
            start_time = time.perf_counter()
            curve_four_estimator.fit(training_features, training_targets)
            fold_durations_by_curve["Curve 4"].append(time.perf_counter() - start_time)
            oof_predictions_by_curve["Curve 4"][test_indices] = np.asarray(
                curve_four_estimator.predict(validation_features), dtype=float
            )

    most_common_curve_two_label = Counter(curve_two_fold_winners).most_common(1)[0][0]
    assert curve_two_last_estimator is not None

    model_specifications: list[tuple[str, str, str, dict[str, Any]]] = [
        (
            "Curve 1",
            "Curve 1: Havelock Physics Model (100% Fr)",
            "Full 100% Fr",
            HavelockPhysicsModel(fit_in_log_space=True).get_params(),
        ),
        (
            "Curve 2",
            f"Curve 2: {most_common_curve_two_label} (Middle Fr)",
            "Middle 50% Fr (Extrapolation)",
            curve_two_last_estimator.get_params(),
        ),
        (
            "Curve 3",
            f"Curve 3: {curve_three_winner_name} (100% Fr)",
            "Full 100% Fr",
            {
                "winning_model_family": curve_three_metadata["winning_model_family"],
                "winning_parameters": curve_three_metadata["winning_parameters"],
                "random_state": int(curve_three_metadata.get("random_state", random_state)),
            },
        ),
        (
            "Curve 4",
            "Curve 4: Physics-Guided Neural Network (100% Fr)",
            "Full 100% Fr",
            PhysicsGuidedNeuralNetwork(random_state=random_state).get_params(),
        ),
    ]

    target_array = target_series.to_numpy(dtype=float)
    interior_boolean_mask = interior_froude_mask.to_numpy(dtype=bool)
    tail_boolean_mask = ~interior_boolean_mask

    evaluation_results: list[FinalModelEvaluationResult] = []
    for (
        curve_identifier,
        model_name,
        training_regime,
        estimator_config,
    ) in model_specifications:
        oof_predictions = oof_predictions_by_curve[curve_identifier]
        mean_training_time = float(np.mean(fold_durations_by_curve[curve_identifier]))

        overall_rmse = float(root_mean_squared_error(target_array, oof_predictions))
        overall_mae = float(mean_absolute_error(target_array, oof_predictions))
        overall_r2 = float(r2_score(target_array, oof_predictions))
        overall_mape = float(
            mean_absolute_percentage_error(target_array, oof_predictions)
        )
        interior_rmse = float(
            root_mean_squared_error(
                target_array[interior_boolean_mask],
                oof_predictions[interior_boolean_mask],
            )
        )
        tail_rmse = float(
            root_mean_squared_error(
                target_array[tail_boolean_mask],
                oof_predictions[tail_boolean_mask],
            )
        )

        evaluation_results.append(
            FinalModelEvaluationResult(
                curve_identifier=curve_identifier,
                model_name=model_name,
                training_regime=training_regime,
                estimator_config=estimator_config,
                root_mean_squared_error=overall_rmse,
                mean_absolute_error=overall_mae,
                r_squared_value=overall_r2,
                mean_absolute_percentage_error_value=overall_mape,
                interior_root_mean_squared_error=interior_rmse,
                tail_root_mean_squared_error=tail_rmse,
                mean_fold_training_time_seconds=mean_training_time,
            )
        )

    min_rmse = min(item.root_mean_squared_error for item in evaluation_results)
    max_rmse = max(item.root_mean_squared_error for item in evaluation_results)
    min_mae = min(item.mean_absolute_error for item in evaluation_results)
    max_mae = max(item.mean_absolute_error for item in evaluation_results)
    min_r2 = min(item.r_squared_value for item in evaluation_results)
    max_r2 = max(item.r_squared_value for item in evaluation_results)
    min_time = min(item.mean_fold_training_time_seconds for item in evaluation_results)
    max_time = max(item.mean_fold_training_time_seconds for item in evaluation_results)

    for item in evaluation_results:
        item.rmse_points = calculate_proportional_points(
            item.root_mean_squared_error, min_rmse, max_rmse, lower_is_better=True
        )
        item.mae_points = calculate_proportional_points(
            item.mean_absolute_error, min_mae, max_mae, lower_is_better=True
        )
        item.r_squared_points = calculate_proportional_points(
            item.r_squared_value, min_r2, max_r2, lower_is_better=False
        )
        item.time_points = calculate_proportional_points(
            item.mean_fold_training_time_seconds,
            min_time,
            max_time,
            lower_is_better=True,
        )
        weighted_points = (
            RMSE_SCORE_WEIGHT * item.rmse_points
            + MAE_SCORE_WEIGHT * item.mae_points
            + R_SQUARED_SCORE_WEIGHT * item.r_squared_points
            + TIME_SCORE_WEIGHT * item.time_points
        )
        item.total_score_percentage = weighted_points * 100.0

    winning_result = max(
        evaluation_results, key=lambda item: item.total_score_percentage
    )

    serialized_results = []
    for item in evaluation_results:
        record_dict = _sanitize_for_json(asdict(item))
        record_dict["oof_predictions"] = _sanitize_for_json(
            oof_predictions_by_curve[item.curve_identifier].tolist()
        )
        serialized_results.append(record_dict)

    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "winning_curve_identifier": winning_result.curve_identifier,
        "winning_model_name": winning_result.model_name,
        "winning_training_regime": winning_result.training_regime,
        "winning_estimator_config": _sanitize_for_json(
            winning_result.estimator_config
        ),
        "winning_score_percentage": winning_result.total_score_percentage,
        "score_weights": {
            "rmse": RMSE_SCORE_WEIGHT,
            "mae": MAE_SCORE_WEIGHT,
            "r_squared": R_SQUARED_SCORE_WEIGHT,
            "time": TIME_SCORE_WEIGHT,
        },
        "outer_splits": outer_splits,
        "random_state": random_state,
        "oof_targets": target_array.tolist(),
        "all_model_results": serialized_results,
    }
    cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    ordered_oof_matrix = np.column_stack(
        [oof_predictions_by_curve[item.curve_identifier] for item in evaluation_results]
    )

    return (
        evaluation_results,
        winning_result.model_name,
        target_array,
        ordered_oof_matrix,
    )


def load_optimal_model_metadata(
    cache_path: str | Path = DEFAULT_OPTIMAL_MODEL_CACHE_PATH,
    auto_run_if_missing: bool = True,
) -> dict[str, Any]:
    """Load the cached winning optimal model metadata dictionary from disk."""
    cache_file = Path(cache_path)
    if not cache_file.exists():
        if not auto_run_if_missing:
            raise FileNotFoundError(
                f"No cached optimal model evaluation found at {cache_file}. "
                "Run `python src/optimal_model.py` first."
            )
        yacht_dataframe = load_yacht_hydrodynamics_data()
        feature_dataframe, target_series, hull_group_series = (
            extract_features_and_target(yacht_dataframe)
        )
        interior_froude_mask = get_interior_froude_mask(yacht_dataframe)
        evaluate_and_cache_optimal_model(
            feature_dataframe=feature_dataframe,
            target_series=target_series,
            hull_group_series=hull_group_series,
            interior_froude_mask=interior_froude_mask,
            cache_path=cache_file,
        )

    return json.loads(cache_file.read_text(encoding="utf-8"))


def optimal_model(
    cache_path: str | Path = DEFAULT_OPTIMAL_MODEL_CACHE_PATH,
    auto_run_if_missing: bool = True,
) -> BaseEstimator:
    """Return an unfitted estimator configured with the cached overall optimal model."""
    metadata = load_optimal_model_metadata(
        cache_path=cache_path,
        auto_run_if_missing=auto_run_if_missing,
    )
    return instantiate_final_estimator(
        curve_identifier=metadata["winning_curve_identifier"],
        estimator_config=metadata["winning_estimator_config"],
        random_state=int(metadata.get("random_state", 42)),
    )


def print_optimal_model_comparison_table(
    model_results: list[FinalModelEvaluationResult],
    winning_model_name: str,
) -> None:
    """Print the MMA3001-style proportional scoreboard across Curves 1–4."""
    print(
        f"\n--- Final 4-Curve Unseen-Hull Comparison (5-Fold GroupKFold | "
        f"Weights: RMSE {RMSE_SCORE_WEIGHT:.0%}, MAE {MAE_SCORE_WEIGHT:.0%}, "
        f"R² {R_SQUARED_SCORE_WEIGHT:.0%}, Time {TIME_SCORE_WEIGHT:.0%}) ---"
    )
    for item in model_results:
        marker = "<-- OPTIMAL" if item.model_name == winning_model_name else ""
        print(
            f"{item.model_name.ljust(50)} | "
            f"RMSE: {item.root_mean_squared_error:6.3f} "
            f"(Int: {item.interior_root_mean_squared_error:5.3f}, "
            f"Tail: {item.tail_root_mean_squared_error:6.3f}) | "
            f"MAE: {item.mean_absolute_error:6.3f} | "
            f"R²: {item.r_squared_value:6.3f} | "
            f"MAPE: {item.mean_absolute_percentage_error_value:6.2%} | "
            f"Time: {item.mean_fold_training_time_seconds:6.4f}s | "
            f"Score: {item.total_score_percentage:6.2f}% {marker}"
        )


if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )
    interior_froude_mask = get_interior_froude_mask(yacht_dataframe)

    results_list, winner_name, _, _ = evaluate_and_cache_optimal_model(
        feature_dataframe=feature_dataframe,
        target_series=target_series,
        hull_group_series=hull_group_series,
        interior_froude_mask=interior_froude_mask,
    )

    print_optimal_model_comparison_table(results_list, winner_name)
    print(f"Saved optimal model cache to: {DEFAULT_OPTIMAL_MODEL_CACHE_PATH}")