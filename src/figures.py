"""Centralized figure generation for all four yacht hydrodynamics resistance curves."""

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    EXPECTED_COLUMN_NAMES,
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
from src.model_selection import (  # noqa: E402
    load_selected_model_metadata,
    run_and_cache_model_selection,
    selected_model,
)
from src.optimal_model import load_optimal_model_metadata  # noqa: E402
from src.pgnn_model import PhysicsGuidedNeuralNetwork  # noqa: E402
from src.phys_model import HavelockPhysicsModel  # noqa: E402

DEFAULT_FIGURES_DIRECTORY = Path(__file__).resolve().parent.parent / "figures"


def build_froude_sweep_dataframe(
    reference_hull_row: pd.Series,
    froude_min: float = 0.125,
    froude_max: float = 0.450,
    num_grid_points: int = 200,
) -> pd.DataFrame:
    """Create a dense Froude-number feature grid for a single fixed yacht hull.

    Parameters
    ----------
    reference_hull_row : pd.Series
        Single row containing the 5 static hull geometry parameters.
    froude_min : float, optional
        Lower bound of the Froude sweep.
    froude_max : float, optional
        Upper bound of the Froude sweep.
    num_grid_points : int, optional
        Number of evenly spaced Froude evaluation points.

    Returns
    -------
    pd.DataFrame
        Feature dataframe with ``num_grid_points`` rows and the 6 model input
        columns ordered to match ``EXPECTED_COLUMN_NAMES[:-1]``.
    """
    froude_grid = np.linspace(froude_min, froude_max, num_grid_points)
    sweep_data: dict[str, np.ndarray] = {}

    for geometry_column in HULL_GEOMETRY_COLUMNS:
        sweep_data[geometry_column] = np.full(
            shape=num_grid_points,
            fill_value=float(reference_hull_row[geometry_column]),
            dtype=float,
        )

    sweep_data["froude_number"] = froude_grid
    feature_columns = EXPECTED_COLUMN_NAMES[:-1]
    return pd.DataFrame(sweep_data)[feature_columns]


def plot_curve_three_parity_grid(
    actual_targets: np.ndarray,
    family_records: list[dict[str, Any]],
    winning_family_name: str,
    output_path: str | Path | None = None,
    show_plot: bool = False,
) -> plt.Figure:
    """Plot a 2x4 Actual vs. Predicted parity grid highlighting the winning Curve 3 model."""
    figure, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=150)
    flattened_axes = axes.flatten()

    min_target = float(np.min(actual_targets))
    max_target = float(np.max(actual_targets))

    for index, record in enumerate(family_records):
        axis = flattened_axes[index]
        family_name = str(record["model_family_name"])
        raw_predictions = [
            np.nan if value is None else float(value)
            for value in record["oof_predictions"]
        ]
        predictions = np.asarray(raw_predictions, dtype=float)
        finite_mask = np.isfinite(predictions)
        is_best_model = family_name == winning_family_name

        if np.any(finite_mask):
            axis.scatter(
                actual_targets[finite_mask],
                predictions[finite_mask],
                alpha=0.55,
                s=24,
                color="purple" if is_best_model else "steelblue",
            )

        axis.plot(
            [min_target, max_target],
            [min_target, max_target],
            color="red",
            linestyle="--",
            linewidth=1.2,
        )
        axis.set_xlabel("Actual $R_R / \\Delta$", fontsize=9)
        axis.set_ylabel("Predicted $R_R / \\Delta$", fontsize=9)
        axis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

        raw_rmse = record.get("root_mean_squared_error")
        rmse_display = f"{float(raw_rmse):.3f}" if raw_rmse is not None else "NaN"
        score_value = float(record.get("total_score_percentage", 0.0))

        axis.set_title(
            f"{family_name}\n"
            f"RMSE: {rmse_display} | Score: {score_value:.2f}%",
            fontsize=9.2,
            color="green" if is_best_model else "black",
            fontweight="bold" if is_best_model else "normal",
        )

    figure.suptitle(
        "Curve 3 Candidate Benchmark: Tuned Log-Target Regressors (Unseen Hull Inner-CV)",
        fontsize=12.5,
        fontweight="bold",
    )
    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=300)

    if show_plot:
        plt.show()

    return figure


def plot_optimal_model_parity_grid(
    actual_targets: np.ndarray,
    model_records: list[dict[str, Any]],
    winning_model_name: str,
    output_path: str | Path | None = None,
    show_plot: bool = False,
) -> plt.Figure:
    """Plot a 2x2 Actual vs. Predicted parity grid across Curves 1–4 from optimal_model.json."""
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=150)
    flattened_axes = axes.flatten()

    min_target = float(np.min(actual_targets))
    max_target = float(np.max(actual_targets))

    for index, record in enumerate(model_records):
        axis = flattened_axes[index]
        model_name = str(record["model_name"])
        predictions = np.asarray(
            [
                np.nan if value is None else float(value)
                for value in record["oof_predictions"]
            ],
            dtype=float,
        )
        finite_mask = np.isfinite(predictions)
        is_optimal = model_name == winning_model_name

        if np.any(finite_mask):
            axis.scatter(
                actual_targets[finite_mask],
                predictions[finite_mask],
                alpha=0.58,
                s=28,
                color="purple" if is_optimal else "steelblue",
            )

        axis.plot(
            [min_target, max_target],
            [min_target, max_target],
            color="red",
            linestyle="--",
            linewidth=1.3,
        )
        axis.set_xlabel("Actual $R_R / \\Delta$", fontsize=9.5)
        axis.set_ylabel("Predicted $R_R / \\Delta$", fontsize=9.5)
        axis.grid(True, linestyle="--", linewidth=0.45, alpha=0.5)

        rmse_val = float(record["root_mean_squared_error"])
        r2_val = float(record["r_squared_value"])
        score_val = float(record["total_score_percentage"])
        title_suffix = " [OPTIMAL]" if is_optimal else ""

        axis.set_title(
            f"{model_name}{title_suffix}\n"
            f"RMSE: {rmse_val:.3f} | R²: {r2_val:.3f} | Score: {score_val:.2f}%",
            fontsize=9.6,
            color="green" if is_optimal else "black",
            fontweight="bold" if is_optimal else "normal",
        )

    figure.suptitle(
        "Final 4-Curve Unseen-Hull Comparison (5-Fold GroupKFold OOF Parity)",
        fontsize=12.5,
        fontweight="bold",
    )
    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=300)

    if show_plot:
        plt.show()

    return figure


def plot_unseen_hull_resistance_comparison(
    held_out_hull_dataframe: pd.DataFrame,
    froude_sweep_dataframe: pd.DataFrame,
    curve_predictions: dict[str, np.ndarray],
    interior_froude_bounds: tuple[float, float] = (0.200, 0.375),
    output_path: str | Path | None = None,
    show_plot: bool = False,
) -> plt.Figure:
    """Plot predicted resistance curves against experimental tow-tank data for one unseen hull.

    Parameters
    ----------
    held_out_hull_dataframe : pd.DataFrame
        The 14 experimental tow-tank rows for the held-out test hull.
    froude_sweep_dataframe : pd.DataFrame
        Dense Froude grid generated for the same held-out hull geometry.
    curve_predictions : dict[str, np.ndarray]
        Mapping from display label to predicted residuary resistance values
        evaluated on ``froude_sweep_dataframe``.
    interior_froude_bounds : tuple[float, float], optional
        Lower and upper Froude bounds shaded to denote Curve 2's training window.
    output_path : str or Path or None, optional
        File path where the figure PNG will be saved if provided.
    show_plot : bool, optional
        Whether to display the interactive Matplotlib window immediately.

    Returns
    -------
    plt.Figure
        Configured Matplotlib figure instance.
    """
    sorted_experimental = held_out_hull_dataframe.sort_values("froude_number")
    experimental_froude = sorted_experimental["froude_number"].to_numpy(dtype=float)
    experimental_resistance = sorted_experimental[TARGET_COLUMN].to_numpy(dtype=float)
    sweep_froude = froude_sweep_dataframe["froude_number"].to_numpy(dtype=float)

    hull_id = int(sorted_experimental[HULL_GROUP_COLUMN].iloc[0])
    slenderness = float(sorted_experimental["length_displacement_ratio"].iloc[0])
    prismatic = float(sorted_experimental["prismatic_coefficient"].iloc[0])
    lcb = float(sorted_experimental["longitudinal_center_of_buoyancy"].iloc[0])

    curve_styles = [
        {"color": "#1f77b4", "linestyle": "-", "linewidth": 2.3},
        {"color": "#d95f02", "linestyle": "--", "linewidth": 2.1},
        {"color": "#2ca02c", "linestyle": "-.", "linewidth": 2.1},
        {"color": "#7570b3", "linestyle": ":", "linewidth": 2.5},
    ]

    figure, axis = plt.subplots(figsize=(9.8, 6.0), dpi=150)

    axis.axvspan(
        interior_froude_bounds[0],
        interior_froude_bounds[1],
        color="#e6ecf5",
        alpha=0.75,
        zorder=0,
        label="Curve 2 Training Window (Middle Fr Slice)",
    )

    axis.scatter(
        experimental_froude,
        experimental_resistance,
        color="#111111",
        s=44,
        zorder=6,
        label="Experimental Tow-Tank Data (Unseen Hull)",
    )

    for index, (curve_label, predicted_values) in enumerate(curve_predictions.items()):
        style = curve_styles[index % len(curve_styles)]
        axis.plot(
            sweep_froude,
            predicted_values,
            label=curve_label,
            zorder=3 + index,
            **style,
        )

    axis.set_title(
        f"Residuary Resistance Prediction on Held-Out Hull #{hull_id} "
        f"($L/\\nabla^{{1/3}}={slenderness:.2f}$, $C_P={prismatic:.3f}$, $LCB={lcb:.2f}$)",
        fontsize=11.5,
        pad=10,
    )
    axis.set_xlabel("Froude Number ($Fr = V / \\sqrt{g L_{WL}}$)", fontsize=10.5)
    axis.set_ylabel("Residuary Resistance per Unit Weight ($R_R / \\Delta$)", fontsize=10.5)
    axis.set_xlim(0.115, 0.460)
    axis.set_ylim(bottom=0.0)
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    axis.legend(loc="upper left", frameon=True, fontsize=9.0)

    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=300)

    if show_plot:
        plt.show()

    return figure


if __name__ == "__main__":
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )
    interior_froude_mask = get_interior_froude_mask(yacht_dataframe)

    first_train_indices, first_test_indices = next(
        GroupKFold(n_splits=5).split(
            feature_dataframe, target_series, hull_group_series
        )
    )
    first_train_interior_indices = first_train_indices[
        interior_froude_mask.iloc[first_train_indices].to_numpy()
    ]

    # Figure 1: Curve 3 2x4 candidate benchmark parity grid
    curve_three_metadata = load_selected_model_metadata(auto_run_if_missing=True)
    if "inner_oof_targets" not in curve_three_metadata or "oof_predictions" not in (
        curve_three_metadata["all_family_results"][0]
    ):
        run_and_cache_model_selection(
            training_features=feature_dataframe.iloc[first_train_indices],
            training_targets=target_series.iloc[first_train_indices],
            training_hull_groups=hull_group_series.iloc[first_train_indices],
        )
        curve_three_metadata = load_selected_model_metadata(auto_run_if_missing=False)

    parity_output_path = DEFAULT_FIGURES_DIRECTORY / "curve3_model_selection_grid.png"
    plot_curve_three_parity_grid(
        actual_targets=np.asarray(
            curve_three_metadata["inner_oof_targets"], dtype=float
        ),
        family_records=curve_three_metadata["all_family_results"],
        winning_family_name=curve_three_metadata["winning_model_family"],
        output_path=parity_output_path,
        show_plot=False,
    )
    print(f"Saved Curve 3 parity grid to: {parity_output_path}")

    # Figure 2: Final 4-Curve 2x2 OOF parity grid from optimal_model.json
    optimal_metadata = load_optimal_model_metadata(auto_run_if_missing=True)
    optimal_parity_path = DEFAULT_FIGURES_DIRECTORY / "optimal_model_parity_grid.png"
    plot_optimal_model_parity_grid(
        actual_targets=np.asarray(optimal_metadata["oof_targets"], dtype=float),
        model_records=optimal_metadata["all_model_results"],
        winning_model_name=optimal_metadata["winning_model_name"],
        output_path=optimal_parity_path,
        show_plot=False,
    )
    print(f"Saved 4-curve optimal parity grid to: {optimal_parity_path}")

    # Figure 3: Unseen-hull Froude sweep comparison across Curves 1–4
    curve_one_model = HavelockPhysicsModel(fit_in_log_space=True).fit(
        feature_dataframe.iloc[first_train_indices],
        target_series.iloc[first_train_indices],
    )
    curve_two_model, curve_two_winner, _ = select_best_interior_detrended_model(
        interior_features=feature_dataframe.iloc[first_train_interior_indices],
        interior_targets=target_series.iloc[first_train_interior_indices],
        interior_hull_groups=hull_group_series.iloc[first_train_indices][
            interior_froude_mask.iloc[first_train_indices].to_numpy()
        ],
    )
    curve_three_winner_name = curve_three_metadata["winning_model_family"]
    curve_three_model = clone(selected_model()).fit(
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
    all_curves_output_path = (
        DEFAULT_FIGURES_DIRECTORY / "resistance_comparison_all_4_curves.png"
    )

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
        output_path=all_curves_output_path,
        show_plot=False,
    )
    print(f"Saved 4-curve comparison figure to: {all_curves_output_path}")

    plt.show()