"""Bounded parameter sweep, MMA3001 proportional scoring, and caching for Curve 3."""

import itertools
import json
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVR

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    extract_features_and_target,
    load_yacht_hydrodynamics_data,
)

DEFAULT_SELECTION_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "curve3_selected_model.json"
)

# Proportional scoring weights (90% predictive accuracy, 10% training runtime)
RMSE_SCORE_WEIGHT = 0.30
MAE_SCORE_WEIGHT = 0.30
R_SQUARED_SCORE_WEIGHT = 0.30
TIME_SCORE_WEIGHT = 0.10


@dataclass
class CandidateEvaluationResult:
    """Stores inner-CV metrics, runtime, and proportional score for a model family."""

    model_family_name: str
    best_parameters: dict[str, Any]
    root_mean_squared_error: float
    mean_absolute_error: float
    r_squared_value: float
    training_time_seconds: float
    rmse_points: float = 0.0
    mae_points: float = 0.0
    r_squared_points: float = 0.0
    time_points: float = 0.0
    total_score_percentage: float = 0.0


def build_base_estimator(
    model_family_name: str,
    random_state: int = 42,
) -> BaseEstimator:
    """Instantiate an unfitted smooth feature-to-log-target pipeline."""
    if model_family_name == "Cubic Spline Ridge":
        return Pipeline(
            steps=[
                ("spline", SplineTransformer(degree=3, include_bias=False)),
                ("scaler", StandardScaler()),
                ("regressor", Ridge()),
            ]
        )

    if model_family_name == "Polynomial Ridge":
        return Pipeline(
            steps=[
                ("polynomial", PolynomialFeatures(include_bias=False)),
                ("scaler", StandardScaler()),
                ("regressor", Ridge()),
            ]
        )

    if model_family_name == "Bayesian Ridge Poly":
        return Pipeline(
            steps=[
                ("polynomial", PolynomialFeatures(include_bias=False)),
                ("scaler", StandardScaler()),
                ("regressor", BayesianRidge()),
            ]
        )

    if model_family_name == "RBF SVR":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("regressor", SVR(kernel="rbf", epsilon=0.02)),
            ]
        )

    if model_family_name == "Kernel Ridge (RBF)":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("regressor", KernelRidge(kernel="rbf")),
            ]
        )

    if model_family_name == "Gaussian Process (Matern 1.5)":
        matern_kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
            length_scale=1.5, length_scale_bounds=(0.2, 10.0), nu=1.5
        ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1.0))
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GaussianProcessRegressor(
                        kernel=matern_kernel,
                        normalize_y=True,
                        n_restarts_optimizer=0,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if model_family_name == "Gaussian Process (Matern 2.5)":
        matern_kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
            length_scale=1.5, length_scale_bounds=(0.2, 10.0), nu=2.5
        ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1.0))
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GaussianProcessRegressor(
                        kernel=matern_kernel,
                        normalize_y=True,
                        n_restarts_optimizer=0,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if model_family_name == "MLP Neural Network":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MLPRegressor(
                        activation="tanh",
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unsupported model family name: '{model_family_name}'.")


def instantiate_configured_estimator(
    model_family_name: str,
    parameters: dict[str, Any],
    random_state: int = 42,
) -> BaseEstimator:
    """Reconstruct an unfitted positive-drag regressor with configured hyperparameters.

    Wraps the configured estimator in ``TransformedTargetRegressor(func=np.log,
    inverse_func=np.exp)`` so every model family predicts strictly positive
    residuary resistance (R_R / Delta > 0) without injecting domain equations.
    """
    normalized_parameters = dict(parameters)
    if "regressor__hidden_layer_sizes" in normalized_parameters:
        normalized_parameters["regressor__hidden_layer_sizes"] = tuple(
            normalized_parameters["regressor__hidden_layer_sizes"]
        )

    configured_pipeline = build_base_estimator(
        model_family_name=model_family_name,
        random_state=random_state,
    ).set_params(**normalized_parameters)

    return TransformedTargetRegressor(
        regressor=configured_pipeline,
        func=np.log,
        inverse_func=np.exp,
    )


def build_bounded_search_grids() -> dict[str, dict[str, list[Any]]]:
    """Define bounded anti-over/underfitting grids across 8 smooth model families."""
    return {
        "Cubic Spline Ridge": {
            "spline__n_knots": [4, 6],
            "regressor__alpha": [0.5, 5.0],
        },
        "Polynomial Ridge": {
            "polynomial__degree": [2, 3, 4],
            "regressor__alpha": [1.0, 15.0],
        },
        "Bayesian Ridge Poly": {
            "polynomial__degree": [2, 3, 4],
        },
        "RBF SVR": {
            "regressor__C": [10.0, 50.0],
            "regressor__gamma": [0.03, 0.08],
        },
        "Kernel Ridge (RBF)": {
            "regressor__alpha": [1e-3, 2e-2],
            "regressor__gamma": [0.03, 0.08],
        },
        "Gaussian Process (Matern 1.5)": {
            "regressor__alpha": [1e-3, 2e-2],
        },
        "Gaussian Process (Matern 2.5)": {
            "regressor__alpha": [1e-3, 2e-2],
        },
        "MLP Neural Network": {
            "regressor__hidden_layer_sizes": [[32, 16], [48, 24]],
            "regressor__alpha": [0.1, 1.0],
        },
    }


def _iter_parameter_combinations(
    parameter_grid: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Expand a parameter grid into concrete parameter dictionaries."""
    parameter_names = list(parameter_grid.keys())
    parameter_values = [parameter_grid[name] for name in parameter_names]
    return [
        dict(zip(parameter_names, combination))
        for combination in itertools.product(*parameter_values)
    ]


def calculate_proportional_points(
    metric_value: float,
    minimum_value: float,
    maximum_value: float,
    lower_is_better: bool = True,
) -> float:
    """Calculate a NaN-safe Min-Max scaled proportional score between 0.0 and 1.0."""
    if (
        not np.isfinite(metric_value)
        or not np.isfinite(minimum_value)
        or not np.isfinite(maximum_value)
    ):
        return 0.0

    if np.isclose(maximum_value, minimum_value):
        return 1.0

    if lower_is_better:
        raw_score = (maximum_value - metric_value) / (maximum_value - minimum_value)
    else:
        raw_score = (metric_value - minimum_value) / (maximum_value - minimum_value)

    return float(np.clip(raw_score, 0.0, 1.0))


def _sanitize_for_json(value: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) into JSON-compliant None values."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _sanitize_for_json(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(item) for item in value]
    return value


def run_and_cache_model_selection(
    training_features: pd.DataFrame,
    training_targets: pd.Series,
    training_hull_groups: pd.Series,
    cache_path: str | Path = DEFAULT_SELECTION_CACHE_PATH,
    inner_splits: int = 4,
    random_state: int = 42,
    verbose: bool = True,
) -> tuple[list[CandidateEvaluationResult], str, np.ndarray, np.ndarray]:
    """Sweep bounded parameters across 8 positive-drag regression families and cache the winner."""
    _ = LinearRegression().fit(training_features, training_targets)

    search_grids = build_bounded_search_grids()
    inner_group_kfold = GroupKFold(n_splits=inner_splits)
    inner_splits_list = list(
        inner_group_kfold.split(
            training_features, training_targets, training_hull_groups
        )
    )

    family_results: list[CandidateEvaluationResult] = []
    family_oof_predictions: dict[str, np.ndarray] = {}
    total_families = len(search_grids)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for family_index, (family_name, parameter_grid) in enumerate(
            search_grids.items(), start=1
        ):
            if verbose:
                print(
                    f"[{family_index}/{total_families}] Tuning {family_name}...",
                    flush=True,
                )

            parameter_combinations = _iter_parameter_combinations(parameter_grid)
            best_finite_record: dict[str, Any] | None = None
            best_fallback_record: dict[str, Any] | None = None

            for candidate_parameters in parameter_combinations:
                oof_predictions = np.zeros(len(training_targets), dtype=float)
                fold_fit_durations: list[float] = []

                for inner_train_indices, inner_validation_indices in inner_splits_list:
                    fold_estimator = instantiate_configured_estimator(
                        model_family_name=family_name,
                        parameters=candidate_parameters,
                        random_state=random_state,
                    )
                    train_x = training_features.iloc[inner_train_indices]
                    train_y = training_targets.iloc[inner_train_indices]
                    val_x = training_features.iloc[inner_validation_indices]

                    fit_start_time = time.perf_counter()
                    fold_estimator.fit(train_x, train_y)
                    fold_fit_durations.append(time.perf_counter() - fit_start_time)

                    oof_predictions[inner_validation_indices] = np.asarray(
                        fold_estimator.predict(val_x), dtype=float
                    )

                mean_training_time = float(np.mean(fold_fit_durations))

                full_train_start_time = time.perf_counter()
                refitted_estimator = instantiate_configured_estimator(
                    model_family_name=family_name,
                    parameters=candidate_parameters,
                    random_state=random_state,
                )
                refitted_estimator.fit(training_features, training_targets)
                refit_duration = time.perf_counter() - full_train_start_time

                is_finite_prediction = bool(np.isfinite(oof_predictions).all())
                if is_finite_prediction:
                    validation_rmse = float(
                        root_mean_squared_error(training_targets, oof_predictions)
                    )
                    validation_mae = float(
                        mean_absolute_error(training_targets, oof_predictions)
                    )
                    validation_r2 = float(r2_score(training_targets, oof_predictions))
                else:
                    validation_rmse = float("nan")
                    validation_mae = float("nan")
                    validation_r2 = float("nan")

                candidate_record = {
                    "parameters": candidate_parameters,
                    "rmse": validation_rmse,
                    "mae": validation_mae,
                    "r2": validation_r2,
                    "time": 0.5 * (mean_training_time + refit_duration),
                    "oof_predictions": oof_predictions,
                }

                if best_fallback_record is None:
                    best_fallback_record = candidate_record

                if is_finite_prediction and (
                    best_finite_record is None
                    or validation_rmse < best_finite_record["rmse"]
                ):
                    best_finite_record = candidate_record

            chosen_record = (
                best_finite_record
                if best_finite_record is not None
                else best_fallback_record
            )
            assert chosen_record is not None

            family_results.append(
                CandidateEvaluationResult(
                    model_family_name=family_name,
                    best_parameters=chosen_record["parameters"],
                    root_mean_squared_error=chosen_record["rmse"],
                    mean_absolute_error=chosen_record["mae"],
                    r_squared_value=chosen_record["r2"],
                    training_time_seconds=chosen_record["time"],
                )
            )
            family_oof_predictions[family_name] = chosen_record["oof_predictions"]

    finite_pool = [
        item
        for item in family_results
        if np.isfinite(item.root_mean_squared_error)
        and np.isfinite(item.mean_absolute_error)
        and np.isfinite(item.r_squared_value)
    ]

    min_rmse = min((item.root_mean_squared_error for item in finite_pool), default=float("nan"))
    max_rmse = max((item.root_mean_squared_error for item in finite_pool), default=float("nan"))
    min_mae = min((item.mean_absolute_error for item in finite_pool), default=float("nan"))
    max_mae = max((item.mean_absolute_error for item in finite_pool), default=float("nan"))
    min_r2 = min((item.r_squared_value for item in finite_pool), default=float("nan"))
    max_r2 = max((item.r_squared_value for item in finite_pool), default=float("nan"))
    min_time = min((item.training_time_seconds for item in finite_pool), default=float("nan"))
    max_time = max((item.training_time_seconds for item in finite_pool), default=float("nan"))

    for item in family_results:
        if not (
            np.isfinite(item.root_mean_squared_error)
            and np.isfinite(item.mean_absolute_error)
            and np.isfinite(item.r_squared_value)
        ):
            item.rmse_points = 0.0
            item.mae_points = 0.0
            item.r_squared_points = 0.0
            item.time_points = 0.0
            item.total_score_percentage = 0.0
        else:
            item.rmse_points = calculate_proportional_points(
                item.root_mean_squared_error, min_rmse, max_rmse, True
            )
            item.mae_points = calculate_proportional_points(
                item.mean_absolute_error, min_mae, max_mae, True
            )
            item.r_squared_points = calculate_proportional_points(
                item.r_squared_value, min_r2, max_r2, False
            )
            item.time_points = calculate_proportional_points(
                item.training_time_seconds, min_time, max_time, True
            )
            weighted_points = (
                RMSE_SCORE_WEIGHT * item.rmse_points
                + MAE_SCORE_WEIGHT * item.mae_points
                + R_SQUARED_SCORE_WEIGHT * item.r_squared_points
                + TIME_SCORE_WEIGHT * item.time_points
            )
            item.total_score_percentage = weighted_points * 100.0

    winning_result = max(
        family_results, key=lambda item: item.total_score_percentage
    )

    serialized_results = []
    for item in family_results:
        record_dict = _sanitize_for_json(asdict(item))
        record_dict["oof_predictions"] = _sanitize_for_json(
            family_oof_predictions[item.model_family_name].tolist()
        )
        serialized_results.append(record_dict)

    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "winning_model_family": winning_result.model_family_name,
        "winning_parameters": winning_result.best_parameters,
        "winning_score_percentage": winning_result.total_score_percentage,
        "score_weights": {
            "rmse": RMSE_SCORE_WEIGHT,
            "mae": MAE_SCORE_WEIGHT,
            "r_squared": R_SQUARED_SCORE_WEIGHT,
            "time": TIME_SCORE_WEIGHT,
        },
        "random_state": random_state,
        "inner_oof_targets": training_targets.to_numpy(dtype=float).tolist(),
        "all_family_results": serialized_results,
    }
    cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    ordered_oof_matrix = np.column_stack(
        [family_oof_predictions[item.model_family_name] for item in family_results]
    )

    return (
        family_results,
        winning_result.model_family_name,
        training_targets.to_numpy(dtype=float),
        ordered_oof_matrix,
    )


def load_selected_model_metadata(
    cache_path: str | Path = DEFAULT_SELECTION_CACHE_PATH,
    auto_run_if_missing: bool = True,
) -> dict[str, Any]:
    """Load the cached winning model metadata dictionary from disk."""
    cache_file = Path(cache_path)
    if not cache_file.exists():
        if not auto_run_if_missing:
            raise FileNotFoundError(
                f"No cached model selection found at {cache_file}. "
                "Run `python src/model_selection.py` first."
            )
        yacht_dataframe = load_yacht_hydrodynamics_data()
        feature_dataframe, target_series, hull_group_series = (
            extract_features_and_target(yacht_dataframe)
        )
        first_train_indices, _ = next(
            GroupKFold(n_splits=5).split(
                feature_dataframe, target_series, hull_group_series
            )
        )
        run_and_cache_model_selection(
            training_features=feature_dataframe.iloc[first_train_indices],
            training_targets=target_series.iloc[first_train_indices],
            training_hull_groups=hull_group_series.iloc[first_train_indices],
            cache_path=cache_file,
        )

    return json.loads(cache_file.read_text(encoding="utf-8"))


def selected_model(
    cache_path: str | Path = DEFAULT_SELECTION_CACHE_PATH,
    auto_run_if_missing: bool = True,
) -> BaseEstimator:
    """Return an unfitted estimator configured with the cached Curve 3 winner."""
    metadata = load_selected_model_metadata(
        cache_path=cache_path,
        auto_run_if_missing=auto_run_if_missing,
    )
    return instantiate_configured_estimator(
        model_family_name=metadata["winning_model_family"],
        parameters=metadata["winning_parameters"],
        random_state=int(metadata.get("random_state", 42)),
    )


def _format_metric(value: float) -> str:
    """Format a floating-point metric or render 'NaN' cleanly when non-finite."""
    if not np.isfinite(value):
        return "   NaN"
    return f"{value:6.3f}"


def print_mma3001_comparison_table(
    family_results: list[CandidateEvaluationResult],
    winning_family_name: str,
) -> None:
    """Print the MMA3001-style weighted proportional comparison scoreboard."""
    print(
        f"\n--- Curve 3 Tuned Model Performance Comparison "
        f"(Weights: RMSE {RMSE_SCORE_WEIGHT:.0%}, MAE {MAE_SCORE_WEIGHT:.0%}, "
        f"R² {R_SQUARED_SCORE_WEIGHT:.0%}, Time {TIME_SCORE_WEIGHT:.0%}) ---"
    )
    for item in family_results:
        marker = "<-- BEST" if item.model_family_name == winning_family_name else ""
        print(
            f"{item.model_family_name.ljust(29)} | "
            f"RMSE: {_format_metric(item.root_mean_squared_error)} | "
            f"MAE: {_format_metric(item.mean_absolute_error)} | "
            f"R²: {_format_metric(item.r_squared_value)} | "
            f"Time: {item.training_time_seconds:6.4f}s | "
            f"Score: {item.total_score_percentage:5.2f}% {marker}"
        )


if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )

    first_train_indices, _ = next(
        GroupKFold(n_splits=5).split(
            feature_dataframe, target_series, hull_group_series
        )
    )

    results_list, winner_name, _, _ = run_and_cache_model_selection(
        training_features=feature_dataframe.iloc[first_train_indices],
        training_targets=target_series.iloc[first_train_indices],
        training_hull_groups=hull_group_series.iloc[first_train_indices],
    )

    print_mma3001_comparison_table(results_list, winner_name)
    for item in results_list:
        if item.model_family_name == winner_name:
            print(f"Cached Winning Hyperparameters: {item.best_parameters}")
    print(f"Saved selection cache to: {DEFAULT_SELECTION_CACHE_PATH}")