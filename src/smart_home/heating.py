"""Heating integration utilities for Smart Home winter extension."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HeatingConfig:
    """Simple heat-pump conversion configuration."""

    cop: float = 3.0


def compute_heating_electrical_load(
    data: pd.DataFrame,
    config: HeatingConfig,
    timestep_hours: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert thermal heating demand to electrical load using a fixed COP."""
    if "space_heat_demand_kw_th" not in data.columns:
        raise ValueError("Winter dataset must include 'space_heat_demand_kw_th'.")
    if config.cop <= 0.0:
        raise ValueError("Heating COP must be > 0.")

    thermal_kw = data["space_heat_demand_kw_th"].to_numpy(dtype=float)
    electrical_kw = thermal_kw / config.cop

    thermal_kwh = thermal_kw * timestep_hours
    electrical_kwh = electrical_kw * timestep_hours
    return thermal_kwh, electrical_kwh


def verify_heating_conversion(
    thermal_kwh: np.ndarray,
    electrical_kwh: np.ndarray,
    cop: float,
    tolerance: float = 1e-6,
) -> dict[str, float | bool]:
    """Verify heating-demand conversion consistency."""
    reconstructed_thermal = electrical_kwh * cop
    max_error = float(np.max(np.abs(thermal_kwh - reconstructed_thermal)))
    return {
        "heating_conversion_ok": bool(max_error <= tolerance),
        "max_heating_conversion_error_kwh": max_error,
    }


def summarize_heating_metrics(
    *,
    thermal_kwh: np.ndarray,
    electrical_kwh: np.ndarray,
    total_grid_import_kwh: float,
    total_grid_export_kwh: float,
    total_net_cost_gbp: float,
) -> dict[str, float]:
    """Build key heating extension metrics."""
    return {
        "total_thermal_demand_kwh_th": float(np.sum(thermal_kwh)),
        "total_electrical_heating_demand_kwh": float(np.sum(electrical_kwh)),
        "total_grid_import_kwh": float(total_grid_import_kwh),
        "total_grid_export_kwh": float(total_grid_export_kwh),
        "total_net_cost_gbp": float(total_net_cost_gbp),
    }
