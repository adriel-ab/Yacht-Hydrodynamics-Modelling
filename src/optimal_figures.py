"""Standalone visualization comparing the cached optimal model against unseen hull data."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    HULL_GROUP_COLUMN,
    TARGET_COLUMN,
    extract_features_and_target,
    load_yacht_hydrodynamics_data,
)
from src.figures import (  # noqa: E402
    DEFAULT_FIGURES_DIRECTORY,
    build_froude_sweep_dataframe,
)
from src.optimal_model import (  # noqa: E402
    load_optimal_model_metadata,
    optimal_model,
)


def plot_optimal_model_unseen_hull(
    held_out_hull_dataframe: pd.DataFrame,
    froude_sweep_dataframe: pd.DataFrame,
    optimal_predictions: np.ndarray,
    optimal_model_name: str,
    output_path: str | Path | None = None,
    show_plot: bool = False,
) -> plt.Figure:
    """Plot ONLY the cached optimal model against unseen experimental tow-tank data."""
    sorted_experimental = held_out_hull_dataframe.sort_values("froude_number")
    experimental_froude = sorted_experimental["froude_number"].to_numpy(dtype=float)
    experimental_resistance = sorted_experimental[TARGET_COLUMN].to_numpy(dtype=float)
    sweep_froude = froude_sweep_dataframe["froude_number"].to_numpy(dtype=float)

    hull_id = int(sorted_experimental[HULL_GROUP_COLUMN].iloc[0])
    slenderness = float(sorted_experimental["length_displacement_ratio"].iloc[0])
    prismatic = float(sorted_experimental["prismatic_coefficient"].iloc[0])
    lcb = float(sorted_experimental["longitudinal_center_of_buoyancy"].iloc[0])

    figure, axis = plt.subplots(figsize=(9.5, 5.8), dpi=150)

    axis.plot(
        sweep_froude,
        optimal_predictions,
        color="purple",
        linestyle="-",
        linewidth=2.5,
        zorder=4,
        label=f"Optimal Model: {optimal_model_name}",
    )

    axis.scatter(
        experimental_froude,
        experimental_resistance,
        color="#111111",
        s=48,
        zorder=6,
        label="Unseen Hull Experimental Tow-Tank Data",
    )

    axis.set_title(
        f"Optimal Model Prediction vs. Unseen Held-Out Hull #{hull_id} "
        f"($L/\\nabla^{{1/3}}={slenderness:.2f}$, $C_P={prismatic:.3f}$, $LCB={lcb:.2f}$)",
        fontsize=11.5,
        pad=10,
    )
    axis.set_xlabel("Froude Number ($Fr = V / \\sqrt{g L_{WL}}$)", fontsize=10.5)
    axis.set_ylabel("Residuary Resistance per Unit Weight ($R_R / \\Delta$)", fontsize=10.5)
    axis.set_xlim(0.115, 0.460)
    axis.set_ylim(bottom=0.0)
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    axis.legend(loc="upper left", frameon=True, fontsize=9.5)

    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=300)

    if show_plot:
        plt.show()

    return figure


def optimal_figure(
    output_path: str | Path | None = DEFAULT_FIGURES_DIRECTORY / "optimal_figure.png",
    show_plot: bool = True,
) -> plt.Figure:
    """Load the cached optimal model, fit on Fold 0 training hulls, and plot vs. unseen hull."""
    yacht_dataframe = load_yacht_hydrodynamics_data()
    feature_dataframe, target_series, hull_group_series = extract_features_and_target(
        yacht_dataframe
    )

    first_train_indices, first_test_indices = next(
        GroupKFold(n_splits=5).split(
            feature_dataframe, target_series, hull_group_series
        )
    )

    optimal_metadata = load_optimal_model_metadata(auto_run_if_missing=True)
    winning_model_name = str(optimal_metadata["winning_model_name"])
    fitted_optimal_estimator = optimal_model().fit(
        feature_dataframe.iloc[first_train_indices],
        target_series.iloc[first_train_indices],
    )

    held_out_dataframe = yacht_dataframe.iloc[first_test_indices]
    selected_hull_id = int(held_out_dataframe[HULL_GROUP_COLUMN].iloc[0])
    single_hull_dataframe = held_out_dataframe[
        held_out_dataframe[HULL_GROUP_COLUMN] == selected_hull_id
    ].copy()

    froude_sweep = build_froude_sweep_dataframe(single_hull_dataframe.iloc[0])
    optimal_predictions = np.asarray(
        fitted_optimal_estimator.predict(froude_sweep), dtype=float
    )

    return plot_optimal_model_unseen_hull(
        held_out_hull_dataframe=single_hull_dataframe,
        froude_sweep_dataframe=froude_sweep,
        optimal_predictions=optimal_predictions,
        optimal_model_name=winning_model_name,
        output_path=output_path,
        show_plot=show_plot,
    )


if __name__ == "__main__":
    destination_path = DEFAULT_FIGURES_DIRECTORY / "optimal_figure.png"
    optimal_figure(output_path=destination_path, show_plot=True)
    print(f"Saved optimal model unseen-hull figure to: {destination_path}")