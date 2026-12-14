"""Governing Havelock wave-making resistance equations shared across models."""

import numpy as np
import pandas as pd

HAVELOCK_PARAMETER_NAMES = [
    "scale_coefficient_c1",
    "froude_exponent_n",
    "wave_barrier_decay_c2",
    "slenderness_exponent_a",
    "prismatic_exponent_b",
    "beam_draught_exponent_g",
    "buoyancy_center_coeff_d",
]


def havelock_wave_resistance(
    froude_number: np.ndarray,
    length_displacement_ratio: np.ndarray,
    prismatic_coefficient: np.ndarray,
    beam_draught_ratio: np.ndarray,
    longitudinal_center_of_buoyancy: np.ndarray,
    scale_coefficient: float,
    froude_exponent: float,
    wave_barrier_decay: float,
    slenderness_exponent: float,
    prismatic_exponent: float,
    beam_draught_exponent: float,
    buoyancy_center_coefficient: float,
) -> np.ndarray:
    """Compute dimensionless residuary resistance via Havelock wave-drag scaling.

    Models the exponential wave-making resistance barrier near hull speed
    (Fr ~ 0.40) coupled with power-law hull slenderness and fullness terms.
    Length-beam ratio (L/B) is omitted because it is algebraically coupled to
    length-displacement ratio and beam-draught ratio via displacement volume.

    Parameters
    ----------
    froude_number : np.ndarray
        Dimensionless Froude number Fr = V / sqrt(g * L).
    length_displacement_ratio : np.ndarray
        Hull slenderness ratio L / nabla**(1/3).
    prismatic_coefficient : np.ndarray
        Longitudinal fullness prismatic coefficient C_P.
    beam_draught_ratio : np.ndarray
        Beam-to-draught ratio B / T.
    longitudinal_center_of_buoyancy : np.ndarray
        Longitudinal center of buoyancy LCB (negative aft of amidships).
    scale_coefficient : float
        Leading proportionality constant c_1 > 0.
    froude_exponent : float
        Power-law velocity scaling exponent n.
    wave_barrier_decay : float
        Exponential wave-drag steepness constant c_2 > 0.
    slenderness_exponent : float
        Power-law exponent on L / nabla**(1/3).
    prismatic_exponent : float
        Power-law exponent on C_P.
    beam_draught_exponent : float
        Power-law exponent on B / T.
    buoyancy_center_coefficient : float
        Exponential sensitivity coefficient on LCB.

    Returns
    -------
    np.ndarray
        Predicted residuary resistance per unit displacement weight (R_R / Delta).
    """
    froude_squared = np.square(froude_number)
    wave_barrier_term = (froude_number**froude_exponent) * np.exp(
        -wave_barrier_decay / froude_squared
    )
    hull_geometry_term = (
        (length_displacement_ratio**slenderness_exponent)
        * (prismatic_coefficient**prismatic_exponent)
        * (beam_draught_ratio**beam_draught_exponent)
        * np.exp(buoyancy_center_coefficient * longitudinal_center_of_buoyancy)
    )
    return scale_coefficient * wave_barrier_term * hull_geometry_term


def unpack_hydrodynamic_features(
    feature_matrix: pd.DataFrame | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ordered hydrodynamic arrays from a DataFrame or NumPy matrix.

    Parameters
    ----------
    feature_matrix : pd.DataFrame or np.ndarray
        Input feature table containing the 6 yacht hydrodynamics predictors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Ordered tuple of ``(froude_number, length_displacement_ratio,
        prismatic_coefficient, beam_draught_ratio,
        longitudinal_center_of_buoyancy)``.
    """
    if isinstance(feature_matrix, pd.DataFrame):
        return (
            feature_matrix["froude_number"].to_numpy(dtype=float),
            feature_matrix["length_displacement_ratio"].to_numpy(dtype=float),
            feature_matrix["prismatic_coefficient"].to_numpy(dtype=float),
            feature_matrix["beam_draught_ratio"].to_numpy(dtype=float),
            feature_matrix["longitudinal_center_of_buoyancy"].to_numpy(dtype=float),
        )

    array_matrix = np.asarray(feature_matrix, dtype=float)
    return (
        array_matrix[:, 5],  # froude_number
        array_matrix[:, 2],  # length_displacement_ratio
        array_matrix[:, 1],  # prismatic_coefficient
        array_matrix[:, 3],  # beam_draught_ratio
        array_matrix[:, 0],  # longitudinal_center_of_buoyancy
    )


def evaluate_havelock_from_features(
    feature_matrix: pd.DataFrame | np.ndarray,
    parameters: np.ndarray,
) -> np.ndarray:
    """Evaluate the Havelock equation directly from a feature table and parameter vector.

    Parameters
    ----------
    feature_matrix : pd.DataFrame or np.ndarray
        Input feature table containing the 6 yacht hydrodynamics predictors.
    parameters : np.ndarray
        7-element parameter vector ordered according to ``HAVELOCK_PARAMETER_NAMES``.

    Returns
    -------
    np.ndarray
        Predicted residuary resistance per unit displacement weight (R_R / Delta).
    """
    (
        froude_number,
        length_displacement_ratio,
        prismatic_coefficient,
        beam_draught_ratio,
        longitudinal_center_of_buoyancy,
    ) = unpack_hydrodynamic_features(feature_matrix)

    return havelock_wave_resistance(
        froude_number,
        length_displacement_ratio,
        prismatic_coefficient,
        beam_draught_ratio,
        longitudinal_center_of_buoyancy,
        *parameters,
    )