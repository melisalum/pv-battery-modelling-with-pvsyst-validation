"""Plotting utilities for Smart Home outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _apply_clean_axes_style(ax: plt.Axes) -> None:
    """Apply consistent, clean styling for portfolio-ready plots."""
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _to_kw(series: pd.Series, timestep_hours: float) -> pd.Series:
    """Convert timestep energy values (kWh) back to average power (kW)."""
    return series / timestep_hours


def plot_soc_comparison(
    policy_results: dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    """Plot SOC trajectories for all policies on one chart."""
    colors = ["#1F77B4", "#2CA02C", "#D62728", "#9467BD", "#8C564B"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for idx, (policy_name, df) in enumerate(policy_results.items()):
        ax.plot(
            df["timestamp"],
            df["soc_kwh"],
            label=policy_name,
            linewidth=1.8,
            color=colors[idx % len(colors)],
        )

    ax.set_title("Battery State of Charge Comparison")
    ax.set_ylabel("SOC (kWh)")
    ax.set_xlabel("Time")
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_power_flows(
    results: pd.DataFrame,
    policy_label: str,
    output_path: Path,
    timestep_hours: float = 0.5,
) -> None:
    """Plot key load supply and PV allocation flows for one policy."""
    timestamps = results["timestamp"]

    load_kw = _to_kw(results["load_kwh"], timestep_hours)
    pv_to_load_kw = _to_kw(results["pv_to_load_kwh"], timestep_hours)
    battery_to_load_kw = _to_kw(results["battery_to_load_kwh"], timestep_hours)
    grid_to_load_kw = _to_kw(results["grid_to_load_kwh"], timestep_hours)

    pv_kw = _to_kw(results["pv_kwh"], timestep_hours)
    pv_to_battery_kw = _to_kw(results["pv_to_battery_kwh"], timestep_hours)
    pv_export_kw = _to_kw(results["pv_export_kwh"], timestep_hours)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].stackplot(
        timestamps,
        pv_to_load_kw,
        battery_to_load_kw,
        grid_to_load_kw,
        labels=["PV->Load", "Battery->Load", "Grid->Load"],
        alpha=0.85,
    )
    axes[0].plot(timestamps, load_kw, color="black", linewidth=1.1, label="Load")
    axes[0].set_ylabel("Power (kW)")
    axes[0].set_title(f"Load Supply Breakdown: {policy_label}")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8, frameon=False)
    _apply_clean_axes_style(axes[0])

    axes[1].stackplot(
        timestamps,
        pv_to_load_kw,
        pv_to_battery_kw,
        pv_export_kw,
        labels=["PV->Load", "PV->Battery", "PV Export"],
        alpha=0.85,
    )
    axes[1].plot(timestamps, pv_kw, color="black", linewidth=1.1, label="PV Generation")
    axes[1].set_ylabel("Power (kW)")
    axes[1].set_xlabel("Time")
    axes[1].set_title("PV Allocation")
    axes[1].legend(loc="upper right", ncol=4, fontsize=8, frameon=False)
    _apply_clean_axes_style(axes[1])

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_energy_breakdown(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot grouped bars for key energy metrics across policies."""
    metrics = [
        "pv_to_load_kwh",
        "pv_to_battery_kwh",
        "battery_to_load_kwh",
        "grid_to_load_kwh",
        "pv_export_kwh",
    ]
    labels = ["PV->Load", "PV->Batt", "Batt->Load", "Grid->Load", "PV Export"]

    plot_df = summary_df.set_index("policy")[metrics]
    ax = plot_df.plot(
        kind="bar",
        figsize=(11, 5),
        width=0.75,
        color=["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD"],
    )
    ax.set_title("Energy Breakdown by Policy")
    ax.set_ylabel("Energy (kWh)")
    ax.set_xlabel("Policy")
    ax.set_xticklabels(plot_df.index, rotation=0)
    _apply_clean_axes_style(ax)
    ax.legend(labels, fontsize=9, frameon=False)

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cost_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot cost and revenue comparison by policy."""
    metrics = ["import_cost_gbp", "export_revenue_gbp", "net_cost_gbp"]
    labels = ["Import Cost", "Export Revenue", "Net Cost"]

    plot_df = summary_df.set_index("policy")[metrics]
    ax = plot_df.plot(
        kind="bar",
        figsize=(10, 5),
        width=0.7,
        color=["#1F77B4", "#2CA02C", "#D62728"],
    )
    ax.set_title("Cost Comparison by Policy")
    ax.set_ylabel("GBP")
    ax.set_xlabel("Policy")
    ax.set_xticklabels(plot_df.index, rotation=0)
    _apply_clean_axes_style(ax)
    ax.legend(labels, fontsize=9, frameon=False)

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_energy_flow_comparison(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Plot key energy-flow metrics for all policies."""
    metrics = [
        "total_grid_import_kwh",
        "total_grid_export_kwh",
        "grid_charging_energy_kwh",
        "battery_charge_throughput_kwh",
        "battery_discharge_to_load_kwh",
    ]
    labels = [
        "Grid Import",
        "Grid Export",
        "Grid->Battery",
        "Battery Charge Throughput",
        "Battery->Load",
    ]

    plot_df = comparison_df.set_index("policy")[metrics]
    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 5.5),
        width=0.74,
        color=["#1F77B4", "#17BECF", "#FF7F0E", "#9467BD", "#2CA02C"],
    )
    ax.set_title("Energy Flow Comparison by Policy")
    ax.set_ylabel("Energy (kWh)")
    ax.set_xlabel("Policy")
    ax.set_xticklabels(plot_df.index, rotation=0)
    _apply_clean_axes_style(ax)
    ax.legend(labels, fontsize=8, frameon=False, ncol=3)

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_ev_charging_profile(
    timestamps: pd.Series,
    ev_profiles_kwh: dict[str, pd.Series],
    output_path: Path,
    timestep_hours: float = 0.5,
) -> None:
    """Plot EV charging power profile for one or more policies."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for policy_name, profile_kwh in ev_profiles_kwh.items():
        power_kw = profile_kwh / timestep_hours
        ax.plot(timestamps, power_kw, linewidth=1.6, label=policy_name)

    ax.set_title("EV Charging Power Profile")
    ax.set_xlabel("Time")
    ax.set_ylabel("EV Charging Power (kW)")
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_ev_daily_required_vs_delivered(daily_df: pd.DataFrame, output_path: Path) -> None:
    """Plot daily required versus delivered EV charging energy."""
    plot_df = daily_df.copy()
    plot_df["day"] = plot_df["day"].astype(str)
    x = range(len(plot_df))

    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.4
    ax.bar([idx - width / 2 for idx in x], plot_df["required_energy_kwh"], width=width, label="Required")
    ax.bar([idx + width / 2 for idx in x], plot_df["delivered_energy_kwh"], width=width, label="Delivered")
    ax.set_title("Daily EV Energy: Required vs Delivered")
    ax.set_xlabel("Day")
    ax.set_ylabel("Energy (kWh)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["day"], rotation=45, ha="right")
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_heating_load_comparison(
    timestamps: pd.Series,
    base_load_kw: pd.Series,
    heating_electrical_kw: pd.Series,
    output_path: Path,
) -> None:
    """Plot base electrical load versus added electrical heating demand."""
    total_with_heating_kw = base_load_kw + heating_electrical_kw

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(timestamps, base_load_kw, label="Base Electrical Load", linewidth=1.3)
    ax.plot(timestamps, heating_electrical_kw, label="Heating Electrical Load", linewidth=1.3)
    ax.plot(timestamps, total_with_heating_kw, label="Total Load with Heating", linewidth=1.6)
    ax.set_title("Winter Load Components")
    ax.set_xlabel("Time")
    ax.set_ylabel("Power (kW)")
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pv_forecast_vs_actual(
    timestamps: pd.Series,
    actual_pv_kw: pd.Series,
    forecast_pv_kw: pd.Series,
    output_path: Path,
) -> None:
    """Plot actual vs forecast PV power."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(timestamps, actual_pv_kw, label="Actual PV", linewidth=1.5)
    ax.plot(timestamps, forecast_pv_kw, label="Forecast PV", linewidth=1.5, linestyle="--")
    ax.set_title("PV Forecast vs Actual")
    ax.set_xlabel("Time")
    ax.set_ylabel("PV Power (kW)")
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pv_forecast_error(
    timestamps: pd.Series,
    actual_pv_kw: pd.Series,
    forecast_pv_kw: pd.Series,
    output_path: Path,
) -> None:
    """Plot PV forecast error over time."""
    error_kw = forecast_pv_kw - actual_pv_kw

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(timestamps, error_kw, linewidth=1.3, color="#D62728")
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title("PV Forecast Error (Forecast - Actual)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Error (kW)")
    _apply_clean_axes_style(ax)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_degradation_cost_comparison(degradation_df: pd.DataFrame, output_path: Path) -> None:
    """Plot net cost with and without degradation cost."""
    plot_df = degradation_df.set_index("policy")[
        ["net_cost_without_degradation_gbp", "net_cost_with_degradation_gbp"]
    ]
    ax = plot_df.plot(
        kind="bar",
        figsize=(10, 4.8),
        width=0.72,
        color=["#1F77B4", "#D62728"],
    )
    ax.set_title("Net Cost Impact of Battery Degradation")
    ax.set_xlabel("Policy")
    ax.set_ylabel("GBP")
    ax.set_xticklabels(plot_df.index, rotation=0)
    _apply_clean_axes_style(ax)
    ax.legend(["Without Degradation", "With Degradation"], frameon=False, fontsize=9)

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_battery_throughput_comparison(degradation_df: pd.DataFrame, output_path: Path) -> None:
    """Plot battery throughput by policy."""
    plot_df = degradation_df.set_index("policy")[["battery_throughput_kwh"]]
    ax = plot_df.plot(kind="bar", figsize=(9.5, 4.5), width=0.65, color=["#9467BD"])
    ax.set_title("Battery Throughput Comparison")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Throughput (kWh)")
    ax.set_xticklabels(plot_df.index, rotation=0)
    _apply_clean_axes_style(ax)
    ax.legend(["Throughput"], frameon=False, fontsize=9)

    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
