"""Battery degradation utilities for Smart Home."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DegradationConfig:
    """Throughput-based degradation settings."""

    cost_per_kwh_throughput_gbp: float = 0.02


def compute_battery_throughput_kwh(results: pd.DataFrame) -> float:
    """Compute total battery throughput used for degradation costing."""
    charge_throughput = results["pv_to_battery_kwh"] + results["grid_to_battery_kwh"]
    discharge_throughput = results["battery_to_load_kwh"]
    return float((charge_throughput + discharge_throughput).sum())


def compute_degradation_cost_gbp(
    results: pd.DataFrame,
    config: DegradationConfig,
) -> dict[str, float]:
    """Compute degradation cost and net cost including degradation."""
    throughput_kwh = compute_battery_throughput_kwh(results)
    degradation_cost = throughput_kwh * config.cost_per_kwh_throughput_gbp
    net_cost_without_deg = float(results["net_cost_gbp"].sum())
    net_cost_with_deg = net_cost_without_deg + degradation_cost
    return {
        "battery_throughput_kwh": throughput_kwh,
        "degradation_cost_gbp": float(degradation_cost),
        "net_cost_without_degradation_gbp": net_cost_without_deg,
        "net_cost_with_degradation_gbp": float(net_cost_with_deg),
    }


def verify_degradation_cost(
    throughput_kwh: float,
    degradation_cost_gbp: float,
    coefficient_gbp_per_kwh: float,
    tolerance: float = 1e-9,
) -> dict[str, float | bool]:
    """Verify consistency of throughput-based degradation cost."""
    expected_cost = throughput_kwh * coefficient_gbp_per_kwh
    abs_error = abs(float(degradation_cost_gbp) - float(expected_cost))
    return {
        "degradation_cost_consistent": bool(abs_error <= tolerance),
        "degradation_cost_abs_error_gbp": float(abs_error),
    }


def add_degradation_columns(
    comparison_df: pd.DataFrame,
    policy_results: dict[str, pd.DataFrame],
    config: DegradationConfig,
) -> pd.DataFrame:
    """Attach throughput/degradation columns to an existing comparison table."""
    rows: list[dict[str, float | str]] = []
    for row in comparison_df.itertuples(index=False):
        policy = str(row.policy)
        details = compute_degradation_cost_gbp(policy_results[policy], config)
        rows.append(
            {
                "policy": policy,
                "battery_throughput_kwh": details["battery_throughput_kwh"],
                "degradation_cost_gbp": details["degradation_cost_gbp"],
                "net_cost_with_degradation_gbp": details["net_cost_with_degradation_gbp"],
            }
        )
    deg_df = pd.DataFrame(rows)
    merged = comparison_df.merge(deg_df, on="policy", how="left")
    return merged
