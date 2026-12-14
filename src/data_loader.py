"""Data ingestion and schema validation for the UCI Yacht Hydrodynamics dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

UCI_YACHT_HYDRODYNAMICS_ID = 243

EXPECTED_COLUMN_NAMES = [
    "longitudinal_center_of_buoyancy",
    "prismatic_coefficient",
    "length_displacement_ratio",
    "beam_draught_ratio",
    "length_beam_ratio",
    "froude_number",
    "residuary_resistance",
]

HULL_GEOMETRY_COLUMNS = [
    "longitudinal_center_of_buoyancy",
    "prismatic_coefficient",
    "length_displacement_ratio",
    "beam_draught_ratio",
    "length_beam_ratio",
]

TARGET_COLUMN = "residuary_resistance"
HULL_GROUP_COLUMN = "hull_group_id"

EXPECTED_ROW_COUNT = 308
EXPECTED_UNIQUE_HULL_COUNT = 22
EXPECTED_RUNS_PER_HULL = 14


def validate_yacht_dataset(yacht_dataframe: pd.DataFrame) -> None:
    """Validate structural, numerical, and physical invariants of the dataset.

    Parameters
    ----------
    yacht_dataframe : pd.DataFrame
        Combined feature and target dataframe prior to hull group assignment.

    Raises
    ------
    ValueError
        If column names, dimensions, missing values, physical bounds, or the
        22-hull by 14-Froude-number experimental matrix fail validation.
    """
    if list(yacht_dataframe.columns) != EXPECTED_COLUMN_NAMES:
        raise ValueError(
            f"Expected columns {EXPECTED_COLUMN_NAMES}, got {list(yacht_dataframe.columns)}."
        )

    expected_shape = (EXPECTED_ROW_COUNT, len(EXPECTED_COLUMN_NAMES))
    if yacht_dataframe.shape != expected_shape:
        raise ValueError(
            f"Expected dataset shape {expected_shape}, got {yacht_dataframe.shape}."
        )

    if yacht_dataframe.isna().any().any():
        raise ValueError("Dataset contains missing (NaN) values.")

    if not np.isfinite(yacht_dataframe.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains non-finite (inf or -inf) values.")

    froude_values = yacht_dataframe["froude_number"]
    if (froude_values < 0.125 - 1e-6).any() or (froude_values > 0.450 + 1e-6).any():
        raise ValueError(
            f"Froude numbers out of expected physical bounds [0.125, 0.450]: "
            f"[{froude_values.min()}, {froude_values.max()}]."
        )

    resistance_values = yacht_dataframe[TARGET_COLUMN]
    if (resistance_values <= 0.0).any():
        raise ValueError("Residuary resistance must be strictly positive across all runs.")

    runs_per_hull = yacht_dataframe.groupby(HULL_GEOMETRY_COLUMNS, sort=False).size()
    if len(runs_per_hull) != EXPECTED_UNIQUE_HULL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_HULL_COUNT} unique hulls, found {len(runs_per_hull)}."
        )

    if not (runs_per_hull == EXPECTED_RUNS_PER_HULL).all():
        raise ValueError(
            f"Expected exactly {EXPECTED_RUNS_PER_HULL} Froude runs per hull, "
            f"got counts: {runs_per_hull.unique().tolist()}."
        )


def _assign_deterministic_hull_groups(yacht_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic integer IDs (0..21) to each unique hull geometry.

    Parameters
    ----------
    yacht_dataframe : pd.DataFrame
        Validated yacht hydrodynamics dataframe.

    Returns
    -------
    pd.DataFrame
        Copy of the input dataframe with an integer ``hull_group_id`` column.
    """
    unique_hulls = (
        yacht_dataframe[HULL_GEOMETRY_COLUMNS]
        .drop_duplicates()
        .sort_values(by=HULL_GEOMETRY_COLUMNS)
        .reset_index(drop=True)
    )
    unique_hulls[HULL_GROUP_COLUMN] = np.arange(len(unique_hulls), dtype=int)

    annotated_dataframe = yacht_dataframe.merge(
        unique_hulls,
        on=HULL_GEOMETRY_COLUMNS,
        how="left",
        validate="many_to_one",
    )
    return annotated_dataframe


def load_yacht_hydrodynamics_data(
    local_fallback_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch, validate, and annotate the UCI Yacht Hydrodynamics dataset.

    Parameters
    ----------
    local_fallback_path : str or Path or None, optional
        Optional path to a local whitespace-delimited ``yacht_hydrodynamics.data``
        file used if the UCI repository API request fails.

    Returns
    -------
    pd.DataFrame
        Validated 308-row dataframe containing the 6 input features, target
        ``residuary_resistance``, and integer ``hull_group_id``.
    """
    try:
        uci_dataset = fetch_ucirepo(id=UCI_YACHT_HYDRODYNAMICS_ID)
        features_dataframe = uci_dataset.data.features.copy()
        targets_dataframe = uci_dataset.data.targets.copy()
        raw_dataframe = pd.concat([features_dataframe, targets_dataframe], axis=1)
    except Exception as fetch_error:
        if local_fallback_path is None:
            raise RuntimeError(
                "Failed to fetch UCI Yacht Hydrodynamics dataset and no "
                "local_fallback_path was provided."
            ) from fetch_error

        fallback_file = Path(local_fallback_path)
        if not fallback_file.exists():
            raise FileNotFoundError(
                f"Fallback dataset file not found at: {fallback_file}"
            ) from fetch_error

        raw_dataframe = pd.read_csv(
            fallback_file,
            sep=r"\s+",
            header=None,
        ).dropna(how="all")

    raw_dataframe.columns = EXPECTED_COLUMN_NAMES
    raw_dataframe = raw_dataframe.astype(float)

    validate_yacht_dataset(raw_dataframe)
    annotated_dataframe = _assign_deterministic_hull_groups(raw_dataframe)
    return annotated_dataframe


def get_interior_froude_mask(
    yacht_dataframe: pd.DataFrame,
    lower_froude_bound: float = 0.200,
    upper_froude_bound: float = 0.375,
    tolerance: float = 1e-6,
) -> pd.Series:
    """Create a boolean mask selecting the central Froude-number training slice.

    The default interval ``[0.200, 0.375]`` selects the middle 8 of the 14
    discrete Froude steps (57.1% of velocity runs per hull), leaving 3 low-speed
    steps and 3 high-speed wave-barrier steps for tail extrapolation testing.

    Parameters
    ----------
    yacht_dataframe : pd.DataFrame
        Validated yacht hydrodynamics dataframe.
    lower_froude_bound : float, optional
        Minimum Froude number included in the interior training window.
    upper_froude_bound : float, optional
        Maximum Froude number included in the interior training window.
    tolerance : float, optional
        Floating-point comparison tolerance for boundary steps.

    Returns
    -------
    pd.Series
        Boolean mask aligned with ``yacht_dataframe.index``.
    """
    if lower_froude_bound >= upper_froude_bound:
        raise ValueError("lower_froude_bound must be strictly less than upper_froude_bound.")

    froude_series = yacht_dataframe["froude_number"]
    interior_mask = (froude_series >= lower_froude_bound - tolerance) & (
        froude_series <= upper_froude_bound + tolerance
    )
    return interior_mask


def extract_features_and_target(
    yacht_dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split the annotated dataframe into features, target, and hull group IDs.

    Parameters
    ----------
    yacht_dataframe : pd.DataFrame
        Annotated dataframe returned by ``load_yacht_hydrodynamics_data``.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series, pd.Series]
        ``(feature_dataframe, target_series, hull_group_series)`` ready for
        cross-validation and model training.
    """
    feature_columns = EXPECTED_COLUMN_NAMES[:-1]
    feature_dataframe = yacht_dataframe[feature_columns].copy()
    target_series = yacht_dataframe[TARGET_COLUMN].copy()
    hull_group_series = yacht_dataframe[HULL_GROUP_COLUMN].copy()