"""Metrics and verification utilities for Smart Home simulation results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from simulate import BatteryConfig


@dataclass(frozen=True)
class VerificationReport:
    """Verification outcomes for one policy simulation."""

    soc_bounds_ok: bool
    charge_power_ok: bool
    discharge_power_ok: bool
    energy_balance_ok: bool
    max_balance_error_kwh: float
    no_simultaneous_charge_discharge_ok: bool
    max_simultaneous_overlap_kwh: float


@dataclass(frozen=True)
class OptimizationVerificationReport:
    """Extra checks specific to the optimization-based policy."""

    final_soc_ok: bool
    grid_nonnegative_ok: bool
    joint_charge_discharge_limit_ok: bool
    max_joint_charge_discharge_kwh: float
    no_simultaneous_charge_discharge_ok: bool
    max_simultaneous_overlap_kwh: float


def compute_policy_comparison_metrics(results: pd.DataFrame, policy_name: str) -> dict[str, float | str]:
    """Compute detailed policy metrics for side-by-side terminal comparison."""
    battery_charge_throughput_kwh = float(
        (results["pv_to_battery_kwh"] + results["grid_to_battery_kwh"]).sum()
    )

    return {
        "policy": policy_name,
        "final_soc_kwh": float(results["soc_kwh"].iloc[-1]),
        "total_grid_import_kwh": float(results["grid_import_kwh"].sum()),
        "total_grid_export_kwh": float(results["pv_export_kwh"].sum()),
        "grid_charging_energy_kwh": float(results["grid_to_battery_kwh"].sum()),
        "battery_charge_throughput_kwh": battery_charge_throughput_kwh,
        "battery_discharge_to_load_kwh": float(results["battery_to_load_kwh"].sum()),
        "import_cost_gbp": float(results["import_cost_gbp"].sum()),
        "export_revenue_gbp": float(results["export_revenue_gbp"].sum()),
        "net_cost_gbp": float(results["net_cost_gbp"].sum()),
    }


def compute_summary_metrics(results: pd.DataFrame, policy_name: str) -> dict[str, float | str]:
    """Compute required aggregate KPIs for one policy run."""
    total_demand_served = float(
        results["pv_to_load_kwh"].sum()
        + results["battery_to_load_kwh"].sum()
        + results["grid_to_load_kwh"].sum()
    )
    pv_generation = float(results["pv_kwh"].sum())
    pv_to_load = float(results["pv_to_load_kwh"].sum())
    pv_to_battery = float(results["pv_to_battery_kwh"].sum())
    battery_to_load = float(results["battery_to_load_kwh"].sum())
    grid_to_load = float(results["grid_to_load_kwh"].sum())
    pv_export = float(results["pv_export_kwh"].sum())
    import_cost = float(results["import_cost_gbp"].sum())
    export_revenue = float(results["export_revenue_gbp"].sum())
    net_cost = import_cost - export_revenue

    return {
        "policy": policy_name,
        "total_demand_served_kwh": total_demand_served,
        "pv_generation_kwh": pv_generation,
        "pv_to_load_kwh": pv_to_load,
        "pv_to_battery_kwh": pv_to_battery,
        "battery_to_load_kwh": battery_to_load,
        "grid_to_load_kwh": grid_to_load,
        "pv_export_kwh": pv_export,
        "import_cost_gbp": import_cost,
        "export_revenue_gbp": export_revenue,
        "net_cost_gbp": net_cost,
    }


def build_summary_table(policy_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create a summary table with one row per policy."""
    rows = [compute_summary_metrics(df, policy_name=name) for name, df in policy_results.items()]
    return pd.DataFrame(rows)


def run_verification_checks(
    results: pd.DataFrame,
    battery: BatteryConfig,
    tolerance: float = 1e-6,
) -> VerificationReport:
    """Run required bounds and balance checks for a policy simulation."""
    soc_ok = bool(
        (results["soc_kwh"] >= -tolerance).all()
        and (results["soc_kwh"] <= battery.capacity_kwh + tolerance).all()
    )
    charge_power_ok = bool((results["charge_power_kw"] <= battery.max_charge_kw + tolerance).all())
    discharge_power_ok = bool((results["discharge_power_kw"] <= battery.max_discharge_kw + tolerance).all())

    max_load_error = float(results["load_balance_error_kwh"].abs().max())
    max_pv_error = float(results["pv_balance_error_kwh"].abs().max())
    max_soc_error = float(results["soc_balance_error_kwh"].abs().max())
    max_balance_error = max(max_load_error, max_pv_error, max_soc_error)
    energy_balance_ok = bool(max_balance_error <= tolerance)

    charge_kwh = results["pv_to_battery_kwh"] + results["grid_to_battery_kwh"]
    discharge_kwh = results["battery_to_load_kwh"]
    simultaneous_overlap = np.minimum(charge_kwh.to_numpy(), discharge_kwh.to_numpy())
    max_overlap = float(simultaneous_overlap.max())
    no_simultaneous_ok = bool(max_overlap <= tolerance)

    return VerificationReport(
        soc_bounds_ok=soc_ok,
        charge_power_ok=charge_power_ok,
        discharge_power_ok=discharge_power_ok,
        energy_balance_ok=energy_balance_ok,
        max_balance_error_kwh=max_balance_error,
        no_simultaneous_charge_discharge_ok=no_simultaneous_ok,
        max_simultaneous_overlap_kwh=max_overlap,
    )


def run_optimization_verification_checks(
    results: pd.DataFrame,
    *,
    initial_soc_kwh: float,
    enforce_final_soc: bool,
    joint_charge_discharge_limit_kwh: float,
    tolerance: float = 1e-6,
) -> OptimizationVerificationReport:
    """Run optimization-specific feasibility checks."""
    final_soc = float(results["soc_kwh"].iloc[-1])
    final_soc_ok = True
    if enforce_final_soc:
        final_soc_ok = abs(final_soc - initial_soc_kwh) <= tolerance

    grid_nonnegative_ok = bool(
        (results["grid_import_kwh"] >= -tolerance).all()
        and (results["pv_export_kwh"] >= -tolerance).all()
    )

    joint_charge_discharge_kwh = (
        results["pv_to_battery_kwh"] + results["grid_to_battery_kwh"] + results["battery_to_load_kwh"]
    )
    max_joint = float(joint_charge_discharge_kwh.max())
    joint_limit_ok = bool(max_joint <= (joint_charge_discharge_limit_kwh + tolerance))

    charge_kwh = results["pv_to_battery_kwh"] + results["grid_to_battery_kwh"]
    discharge_kwh = results["battery_to_load_kwh"]
    simultaneous_overlap = np.minimum(charge_kwh.to_numpy(), discharge_kwh.to_numpy())
    max_overlap = float(simultaneous_overlap.max())
    no_simultaneous_ok = bool(max_overlap <= tolerance)

    return OptimizationVerificationReport(
        final_soc_ok=final_soc_ok,
        grid_nonnegative_ok=grid_nonnegative_ok,
        joint_charge_discharge_limit_ok=joint_limit_ok,
        max_joint_charge_discharge_kwh=max_joint,
        no_simultaneous_charge_discharge_ok=no_simultaneous_ok,
        max_simultaneous_overlap_kwh=max_overlap,
    )


def verification_report_to_text(policy_name: str, report: VerificationReport) -> str:
    """Create a concise verification report line for terminal output."""
    return (
        f"{policy_name}: "
        f"soc_bounds_ok={report.soc_bounds_ok}, "
        f"charge_power_ok={report.charge_power_ok}, "
        f"discharge_power_ok={report.discharge_power_ok}, "
        f"energy_balance_ok={report.energy_balance_ok}, "
        "no_simultaneous_charge_discharge_ok="
        f"{report.no_simultaneous_charge_discharge_ok}, "
        f"max_balance_error_kwh={report.max_balance_error_kwh:.3e}"
    )
