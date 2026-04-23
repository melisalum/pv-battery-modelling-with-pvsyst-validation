"""Data loading utilities for the smart home simulation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp",
    "pv_kw",
    "base_load_kw",
    "import_tariff_gbp_per_kwh",
    "export_price_gbp_per_kwh",
}


class DataValidationError(ValueError):
    """Raised when the input dataset does not satisfy expected constraints."""


def _validate_columns(df: pd.DataFrame) -> None:
    """Ensure all required columns exist."""
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")


def _validate_timestep(df: pd.DataFrame, expected_hours: float, tol: float = 1e-9) -> None:
    """Validate that timestamp spacing is uniformly equal to the expected timestep."""
    deltas = df["timestamp"].diff().dropna().dt.total_seconds() / 3600.0
    if deltas.empty:
        return
    if not np.all(np.isclose(deltas.to_numpy(), expected_hours, atol=tol)):
        unique_steps = np.sort(deltas.unique())
        raise DataValidationError(
            "Unexpected timestep spacing (hours): "
            f"{unique_steps}. Expected {expected_hours}."
        )


def load_smart_home_data(csv_path: Path | str, timestep_hours: float = 0.5) -> pd.DataFrame:
    """Load and validate the Smart Home dataset.

    Args:
        csv_path: Path to the smart-home CSV file.
        timestep_hours: Expected dataset timestep in hours.

    Returns:
        Clean dataframe sorted by timestamp with normalized column names.
    """
    df = pd.read_csv(csv_path)
    _validate_columns(df)

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df = df.sort_values("timestamp").reset_index(drop=True)

    rename_map = {
        "base_load_kw": "load_kw",
        "import_tariff_gbp_per_kwh": "import_tariff_gbp_per_kwh",
        "export_price_gbp_per_kwh": "export_tariff_gbp_per_kwh",
    }
    df = df.rename(columns=rename_map)

    numeric_cols = ["pv_kw", "load_kw", "import_tariff_gbp_per_kwh", "export_tariff_gbp_per_kwh"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if (df[["pv_kw", "load_kw"]] < 0.0).any().any():
        raise DataValidationError("PV and load must be non-negative.")

    _validate_timestep(df, expected_hours=timestep_hours)
    return df
