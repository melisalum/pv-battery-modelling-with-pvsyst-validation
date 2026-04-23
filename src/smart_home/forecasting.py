"""PV forecasting and forecast-aware policy utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from policies import PolicyDecision, TariffThresholds


def build_persistence_forecast(pv_kw: pd.Series | np.ndarray) -> np.ndarray:
    """Create a one-step persistence PV forecast."""
    actual = np.asarray(pv_kw, dtype=float)
    if actual.size == 0:
        return actual.copy()
    forecast = np.zeros_like(actual)
    forecast[0] = actual[0]
    forecast[1:] = actual[:-1]
    return forecast


def build_moving_average_forecast(pv_kw: pd.Series | np.ndarray, window_steps: int = 4) -> np.ndarray:
    """Create a causal moving-average PV forecast."""
    actual = np.asarray(pv_kw, dtype=float)
    if actual.size == 0:
        return actual.copy()
    window_steps = max(1, int(window_steps))
    forecast = np.zeros_like(actual)
    for idx in range(actual.size):
        start = max(0, idx - window_steps)
        history = actual[start:idx]
        forecast[idx] = actual[idx] if history.size == 0 else float(np.mean(history))
    return forecast


def compute_forecast_error_metrics(
    actual_pv_kw: np.ndarray,
    forecast_pv_kw: np.ndarray,
) -> dict[str, float]:
    """Compute MAE and RMSE for PV forecast quality."""
    error = np.asarray(forecast_pv_kw, dtype=float) - np.asarray(actual_pv_kw, dtype=float)
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    return {"pv_forecast_mae_kw": mae, "pv_forecast_rmse_kw": rmse}


def verify_forecast_metrics(
    actual_pv_kw: np.ndarray,
    forecast_pv_kw: np.ndarray,
    metrics: dict[str, float],
    tolerance: float = 1e-9,
) -> dict[str, float | bool]:
    """Verify MAE/RMSE calculations are internally consistent."""
    recomputed = compute_forecast_error_metrics(actual_pv_kw, forecast_pv_kw)
    mae_error = abs(float(metrics["pv_forecast_mae_kw"]) - recomputed["pv_forecast_mae_kw"])
    rmse_error = abs(float(metrics["pv_forecast_rmse_kw"]) - recomputed["pv_forecast_rmse_kw"])
    return {
        "forecast_metrics_consistent": bool(mae_error <= tolerance and rmse_error <= tolerance),
        "forecast_mae_error_abs": float(mae_error),
        "forecast_rmse_error_abs": float(rmse_error),
    }


@dataclass(frozen=True)
class ForecastPolicyConfig:
    """Config for the forecast-aware tariff policy."""

    lookahead_steps: int = 6
    grid_charge_target_soc_fraction: float = 0.35
    reserve_soc_fraction: float = 0.05
    low_pv_to_load_ratio: float = 0.35
    high_pv_to_load_ratio: float = 0.9


def make_forecast_aware_policy(
    *,
    forecast_pv_kw: np.ndarray,
    expected_load_kw: np.ndarray,
    timestep_hours: float,
    config: ForecastPolicyConfig | None = None,
):
    """Build a forecast-aware policy closure for receding-horizon dispatch."""
    cfg = config or ForecastPolicyConfig()
    n_steps = int(len(forecast_pv_kw))
    counter = {"idx": 0}

    def _policy(
        *,
        remaining_load_kwh: float,
        soc_fraction: float,
        import_tariff: float,
        export_tariff: float,
        thresholds: TariffThresholds,
        max_step_charge_kwh: float,
    ) -> PolicyDecision:
        del export_tariff
        step = counter["idx"]
        counter["idx"] += 1
        if step >= n_steps:
            step = n_steps - 1

        lookahead_end = min(n_steps, step + cfg.lookahead_steps)
        forecast_pv_horizon_kwh = float(np.sum(forecast_pv_kw[step:lookahead_end]) * timestep_hours)
        expected_load_horizon_kwh = float(np.sum(expected_load_kw[step:lookahead_end]) * timestep_hours)

        low_pv_ahead = forecast_pv_horizon_kwh <= (cfg.low_pv_to_load_ratio * expected_load_horizon_kwh)
        high_pv_ahead = forecast_pv_horizon_kwh >= (cfg.high_pv_to_load_ratio * expected_load_horizon_kwh)

        # High tariff hours: discharge to reduce expensive imports.
        if import_tariff >= thresholds.high_import_tariff:
            return PolicyDecision(discharge_request_kwh=max(0.0, remaining_load_kwh), grid_charge_request_kwh=0.0)

        # Very low tariff and weak PV forecast: opportunistically top up from grid.
        if (
            import_tariff <= thresholds.very_low_import_tariff
            and low_pv_ahead
            and soc_fraction < cfg.grid_charge_target_soc_fraction
        ):
            return PolicyDecision(discharge_request_kwh=0.0, grid_charge_request_kwh=max_step_charge_kwh)

        # If strong PV is expected soon, avoid discharging now to reduce avoidable cycling.
        if high_pv_ahead and import_tariff < thresholds.high_import_tariff:
            return PolicyDecision(discharge_request_kwh=0.0, grid_charge_request_kwh=0.0)

        # Otherwise fall back to self-consumption with a small reserve.
        if soc_fraction > cfg.reserve_soc_fraction:
            return PolicyDecision(discharge_request_kwh=max(0.0, remaining_load_kwh), grid_charge_request_kwh=0.0)

        return PolicyDecision(discharge_request_kwh=0.0, grid_charge_request_kwh=0.0)

    return _policy
