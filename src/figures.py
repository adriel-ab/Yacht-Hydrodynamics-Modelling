"""Visualization utilities for comparing hydrodynamic resistance models across Froude regimes."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    EXPECTED_COLUMN_NAMES,
    HULL_GEOMETRY_COLUMNS,
    HULL_GROUP_COLUMN,
    TARGET_COLUMN,
    extract_features_and_target,
    load_yacht_hydrodynamics_data,
)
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


def plot_unseen_hull_resistance_comparison(
    held_out_hull_dataframe: pd.DataFrame,
    froude_sweep_dataframe: pd.DataFrame,
    curve_predictions: dict[str, np.ndarray],
    interior_froude_bounds: tuple[float, float] = (0.200, 0.375),
    output_path: str | Path | None = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Plot predicted resistance curves against experimental tow-tank data for one unseen hull.

    Parameters
    ----------
    held_out_hull_dataframe : pd.DataFrame
        The 14 experimental tow-tank rows for the held-out test hull.
    froude_sweep_dataframe : pd.DataFrame
        Dense Froude grid generated for the same held-out hull geometry.
    curve_predictions : dict[str, np.ndarray]
        Mapping from display label (e.g., ``'Curve 1: Havelock Physics (100% Fr)'``)
        to predicted residuary resistance values evaluated on ``froude_sweep_dataframe``.
    interior_froude_bounds : tuple[float, float], optional
        Lower and upper Froude bounds shaded to denote Curve 2's training window.
    output_path : str or Path or None, optional
        File path where the figure PNG will be saved if provided.
    show_plot : bool, optional
        Whether to display the interactive Matplotlib window.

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
        {"color": "#7570b3", "linestyle": ":", "linewidth": 2.4},
    ]

    figure, axis = plt.subplots(figsize=(9.5, 5.8), dpi=150)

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
        s=42,
        zorder=5,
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
    axis.legend(loc="upper left", frameon=True, fontsize=9.2)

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

    group_kfold = GroupKFold(n_splits=5)
    train_indices, test_indices = next(
        group_kfold.split(feature_dataframe, target_series, hull_group_series)
    )

    havelock_model = HavelockPhysicsModel(fit_in_log_space=True)
    havelock_model.fit(
        feature_dataframe.iloc[train_indices],
        target_series.iloc[train_indices],
    )

    held_out_dataframe = yacht_dataframe.iloc[test_indices]
    selected_hull_id = int(held_out_dataframe[HULL_GROUP_COLUMN].iloc[0])
    single_hull_dataframe = held_out_dataframe[
        held_out_dataframe[HULL_GROUP_COLUMN] == selected_hull_id
    ].copy()

    single_hull_features = single_hull_dataframe[EXPECTED_COLUMN_NAMES[:-1]]
    single_hull_predictions = havelock_model.predict(single_hull_features)
    hull_rmse = root_mean_squared_error(
        single_hull_dataframe[TARGET_COLUMN], single_hull_predictions
    )
    hull_mape = mean_absolute_percentage_error(
        single_hull_dataframe[TARGET_COLUMN], single_hull_predictions
    )

    froude_sweep = build_froude_sweep_dataframe(single_hull_dataframe.iloc[0])
    curve_one_sweep_predictions = havelock_model.predict(froude_sweep)

    output_figure_path = DEFAULT_FIGURES_DIRECTORY / "resistance_comparison_curve1.png"
    print(f"Held-out Hull #{selected_hull_id} — Curve 1 RMSE: {hull_rmse:.4f}, MAPE: {hull_mape:.2%}")
    print(f"Saving figure to: {output_figure_path}")

    plot_unseen_hull_resistance_comparison(
        held_out_hull_dataframe=single_hull_dataframe,
        froude_sweep_dataframe=froude_sweep,
        curve_predictions={
            "Curve 1: Havelock Physics Model (100% Fr)": curve_one_sweep_predictions,
        },
        output_path=output_figure_path,
        show_plot=True,
    )