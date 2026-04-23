"""Run Smart Home base and extension scenarios end-to-end."""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from degradation import (
    DegradationConfig,
    add_degradation_columns,
    compute_battery_throughput_kwh,
    verify_degradation_cost,
)
from ev import (
    build_daily_ev_required_vs_delivered,
    build_ev_optimization_inputs,
    build_heuristic_ev_profile,
    load_ev_events,
    map_ev_events_to_timesteps,
    summarize_ev_metrics,
    verify_ev_delivery,
)
from forecasting import (
    ForecastPolicyConfig,
    build_persistence_forecast,
    compute_forecast_error_metrics,
    make_forecast_aware_policy,
    verify_forecast_metrics,
)
from heating import HeatingConfig, compute_heating_electrical_load, verify_heating_conversion
from load_data import load_smart_home_data
from metrics import (
    OptimizationVerificationReport,
    VerificationReport,
    build_summary_table,
    compute_policy_comparison_metrics,
    run_optimization_verification_checks,
    run_verification_checks,
    verification_report_to_text,
)
from optimize import EVOptimizationInputs, OptimizationConfig, optimize_cost_min_dispatch
from pvsyst_compare import run_pvsyst_comparison
from plots import (
    plot_battery_throughput_comparison,
    plot_cost_comparison,
    plot_degradation_cost_comparison,
    plot_energy_breakdown,
    plot_energy_flow_comparison,
    plot_ev_charging_profile,
    plot_ev_daily_required_vs_delivered,
    plot_heating_load_comparison,
    plot_power_flows,
    plot_pv_forecast_error,
    plot_pv_forecast_vs_actual,
    plot_soc_comparison,
)
from policies import derive_tariff_thresholds, simple_self_consumption_policy, tariff_aware_policy
from simulate import BatteryConfig, simulate_policy


POLICY_1_NAME = "Policy 1 - Self-Consumption"
POLICY_2_NAME = "Policy 2 - Tariff-Aware"
POLICY_3_NAME = "Policy 3 - Optimised Cost"
POLICY_4_NAME = "Policy 4 - Forecast-Aware"


PolicyFn = Callable[..., object]


@dataclass(frozen=True)
class ExtensionSwitches:
    """Switches to run scenario subsets."""

    base: bool = True
    ev: bool = True
    heating: bool = True
    forecasting: bool = True
    degradation: bool = True
    pvsyst: bool = True


@dataclass
class PolicySuiteArtifacts:
    """Outputs from one policy-comparison run."""

    comparison_df: pd.DataFrame
    energy_summary_df: pd.DataFrame
    savings_df: pd.DataFrame
    policy_results: dict[str, pd.DataFrame]
    verification_reports: dict[str, VerificationReport]
    final_soc_checks: dict[str, bool]
    optimization_report: OptimizationVerificationReport | None
    optimization_diagnostics: dict[str, float | bool | str] | None


def _slug_policy(policy_name: str) -> str:
    """Create filesystem-safe slug from policy name."""
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in policy_name)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def _parse_extension_switches(extensions_arg: str) -> ExtensionSwitches:
    """Parse extension-selection argument."""
    selected = {part.strip().lower() for part in extensions_arg.split(",") if part.strip()}
    if not selected or "all" in selected:
        return ExtensionSwitches()
    return ExtensionSwitches(
        base="base" in selected,
        ev="ev" in selected,
        heating="heating" in selected,
        forecasting="forecasting" in selected,
        degradation="degradation" in selected,
        pvsyst="pvsyst" in selected,
    )


def _resolve_input_path(root_dir: Path, filename: str) -> Path:
    """Resolve an input dataset path under the data directory."""
    resolved = root_dir / "data" / filename
    if resolved.exists():
        return resolved
    raise FileNotFoundError(f"Could not find input file: {resolved}")


def _build_standard_cost_savings(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Build standard percentage-cost-savings table where policies exist."""
    net_cost = comparison_df.set_index("policy")["net_cost_gbp"].to_dict()
    rows: list[dict[str, float | str]] = []

    def _add_row(label: str, candidate: str, baseline: str) -> None:
        if candidate not in net_cost or baseline not in net_cost:
            return
        baseline_cost = float(net_cost[baseline])
        candidate_cost = float(net_cost[candidate])
        savings = float("nan") if baseline_cost == 0.0 else ((baseline_cost - candidate_cost) / baseline_cost) * 100.0
        rows.append({"comparison": label, "cost_savings_percent": savings})

    _add_row("Policy 2 vs Policy 1", POLICY_2_NAME, POLICY_1_NAME)
    _add_row("Policy 3 vs Policy 1", POLICY_3_NAME, POLICY_1_NAME)
    _add_row("Policy 3 vs Policy 2", POLICY_3_NAME, POLICY_2_NAME)
    _add_row("Policy 4 vs Policy 1", POLICY_4_NAME, POLICY_1_NAME)
    _add_row("Policy 4 vs Policy 2", POLICY_4_NAME, POLICY_2_NAME)

    if not rows and len(net_cost) >= 2:
        policies = list(comparison_df["policy"])
        baseline = policies[0]
        for candidate in policies[1:]:
            _add_row(f"{candidate} vs {baseline}", candidate, baseline)

    return pd.DataFrame(rows)


def run_policy_suite(
    *,
    data: pd.DataFrame,
    battery: BatteryConfig,
    results_dir: Path,
    policy_runs: list[tuple[str, PolicyFn]],
    include_optimised_policy: bool = True,
    optimised_policy_name: str = POLICY_3_NAME,
    optimization_config: OptimizationConfig | None = None,
    additional_load_heuristic_kwh: np.ndarray | None = None,
    additional_load_optim_kwh: np.ndarray | None = None,
    ev_optim_inputs: EVOptimizationInputs | None = None,
    soc_target_kwh: float | None = None,
    terminal_enforcement_steps: int = 4,
    heuristic_ev_charge_profile_kwh: np.ndarray | None = None,
) -> PolicySuiteArtifacts:
    """Run policies, save core outputs, and return scenario artifacts."""
    results_dir.mkdir(parents=True, exist_ok=True)
    thresholds = derive_tariff_thresholds(data["import_tariff_gbp_per_kwh"])
    target_soc = battery.initial_soc_kwh if soc_target_kwh is None else float(soc_target_kwh)

    policy_results: dict[str, pd.DataFrame] = {}
    verification_reports: dict[str, VerificationReport] = {}
    final_soc_checks: dict[str, bool] = {}
    optimization_report: OptimizationVerificationReport | None = None
    optimization_diagnostics: dict[str, float | bool | str] | None = None

    for policy_name, policy_fn in policy_runs:
        sim_results = simulate_policy(
            data=data,
            battery=battery,
            policy_fn=policy_fn,
            thresholds=thresholds,
            timestep_hours=0.5,
            enforce_final_soc=True,
            final_soc_target_kwh=target_soc,
            terminal_enforcement_steps=terminal_enforcement_steps,
            additional_electrical_load_kwh=additional_load_heuristic_kwh,
        )

        if heuristic_ev_charge_profile_kwh is not None:
            sim_results["ev_charge_kwh"] = heuristic_ev_charge_profile_kwh
            sim_results["ev_charge_power_kw"] = heuristic_ev_charge_profile_kwh / 0.5
            sim_results["ev_cumulative_energy_kwh"] = np.cumsum(heuristic_ev_charge_profile_kwh)

        policy_results[policy_name] = sim_results
        verification_reports[policy_name] = run_verification_checks(sim_results, battery)
        final_soc_checks[policy_name] = abs(float(sim_results["soc_kwh"].iloc[-1]) - target_soc) <= 1e-6

    if include_optimised_policy:
        optimization_cfg = optimization_config or OptimizationConfig(
            enforce_final_soc=True,
            throughput_penalty_gbp_per_kwh=1e-6,
        )
        optimization_load = additional_load_optim_kwh

        opt_results, optimization_diagnostics = optimize_cost_min_dispatch(
            data=data,
            battery=battery,
            timestep_hours=0.5,
            config=optimization_cfg,
            additional_electrical_load_kwh=optimization_load,
            ev_inputs=ev_optim_inputs,
        )
        opt_results["ev_cumulative_energy_kwh"] = np.cumsum(opt_results["ev_charge_kwh"])

        policy_results[optimised_policy_name] = opt_results
        verification_reports[optimised_policy_name] = run_verification_checks(opt_results, battery)
        optimization_report = run_optimization_verification_checks(
            opt_results,
            initial_soc_kwh=target_soc,
            enforce_final_soc=bool(optimization_diagnostics["enforce_final_soc"]),
            joint_charge_discharge_limit_kwh=float(optimization_diagnostics["charge_discharge_joint_limit_kwh"]),
        )
        final_soc_checks[optimised_policy_name] = optimization_report.final_soc_ok

    policy_order = [name for name, _ in policy_runs]
    if include_optimised_policy:
        policy_order.append(optimised_policy_name)

    energy_summary_df = build_summary_table({name: policy_results[name] for name in policy_order})
    comparison_rows = [compute_policy_comparison_metrics(policy_results[name], name) for name in policy_order]
    comparison_df = pd.DataFrame(comparison_rows)[
        [
            "policy",
            "final_soc_kwh",
            "total_grid_import_kwh",
            "total_grid_export_kwh",
            "grid_charging_energy_kwh",
            "battery_charge_throughput_kwh",
            "battery_discharge_to_load_kwh",
            "import_cost_gbp",
            "export_revenue_gbp",
            "net_cost_gbp",
        ]
    ]
    savings_df = _build_standard_cost_savings(comparison_df)

    comparison_df.to_csv(results_dir / "summary_metrics.csv", index=False)
    energy_summary_df.to_csv(results_dir / "summary_energy_metrics.csv", index=False)
    savings_df.to_csv(results_dir / "cost_savings.csv", index=False)

    plot_soc_comparison({name: policy_results[name] for name in policy_order}, results_dir / "soc_policy_comparison.png")
    for idx, policy_name in enumerate(policy_order, start=1):
        plot_power_flows(
            policy_results[policy_name],
            policy_label=policy_name,
            output_path=results_dir / f"power_flows_policy{idx}.png",
            timestep_hours=0.5,
        )
    plot_cost_comparison(comparison_df, results_dir / "cost_comparison.png")
    plot_energy_flow_comparison(comparison_df, results_dir / "energy_flow_comparison.png")
    # Keep compatibility with existing artifact naming.
    plot_energy_flow_comparison(comparison_df, results_dir / "energy_breakdown.png")
    plot_energy_breakdown(energy_summary_df, results_dir / "energy_breakdown_detailed.png")

    return PolicySuiteArtifacts(
        comparison_df=comparison_df,
        energy_summary_df=energy_summary_df,
        savings_df=savings_df,
        policy_results=policy_results,
        verification_reports=verification_reports,
        final_soc_checks=final_soc_checks,
        optimization_report=optimization_report,
        optimization_diagnostics=optimization_diagnostics,
    )


def _print_suite_headline(name: str, artifacts: PolicySuiteArtifacts) -> None:
    """Print concise terminal summary for one scenario."""
    print(f"\n[{name}]")
    print(f" - all_policies_meet_final_soc_target={all(artifacts.final_soc_checks.values())}")
    print(" - verification:")
    for policy_name, report in artifacts.verification_reports.items():
        print(f"   {verification_report_to_text(policy_name, report)}")
    print(" - net_cost_gbp:")
    for row in artifacts.comparison_df.itertuples(index=False):
        print(f"   {row.policy}: {row.net_cost_gbp:.3f}")


def run_base_scenario(root_dir: Path, results_root: Path, summer_data: pd.DataFrame, battery: BatteryConfig) -> None:
    """Run base scenario with the existing three policies."""
    base_dir = results_root / "base"
    artifacts = run_policy_suite(
        data=summer_data,
        battery=battery,
        results_dir=base_dir,
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
        ],
        include_optimised_policy=True,
        optimization_config=OptimizationConfig(enforce_final_soc=True, throughput_penalty_gbp_per_kwh=1e-6),
    )

    # Maintain legacy root outputs by mirroring base scenario key artifacts.
    for filename in [
        "summary_metrics.csv",
        "summary_energy_metrics.csv",
        "cost_savings.csv",
        "soc_policy_comparison.png",
        "cost_comparison.png",
        "energy_flow_comparison.png",
        "energy_breakdown.png",
        "energy_breakdown_detailed.png",
    ]:
        shutil.copy2(base_dir / filename, results_root / filename)
    for idx in [1, 2, 3]:
        shutil.copy2(base_dir / f"power_flows_policy{idx}.png", results_root / f"power_flows_policy{idx}.png")

    _print_suite_headline("BASE", artifacts)


def run_ev_scenario(root_dir: Path, results_root: Path, summer_data: pd.DataFrame, battery: BatteryConfig) -> None:
    """Run EV extension scenario."""
    ev_dir = results_root / "ev"
    ev_dir.mkdir(parents=True, exist_ok=True)

    events = load_ev_events(_resolve_input_path(root_dir, "ev_events.csv"))
    event_windows = map_ev_events_to_timesteps(
        summer_data["timestamp"],
        events,
        timestep_hours=0.5,
    )
    heuristic_ev_profile_kwh, heuristic_schedule_df = build_heuristic_ev_profile(event_windows, len(summer_data))
    heuristic_schedule_df.to_csv(ev_dir / "ev_heuristic_schedule_windows.csv", index=False)

    ev_optim_inputs = build_ev_optimization_inputs(event_windows, len(summer_data))
    artifacts = run_policy_suite(
        data=summer_data,
        battery=battery,
        results_dir=ev_dir,
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
        ],
        include_optimised_policy=True,
        optimization_config=OptimizationConfig(enforce_final_soc=True, throughput_penalty_gbp_per_kwh=1e-6),
        additional_load_heuristic_kwh=heuristic_ev_profile_kwh,
        additional_load_optim_kwh=None,
        ev_optim_inputs=ev_optim_inputs,
        heuristic_ev_charge_profile_kwh=heuristic_ev_profile_kwh,
    )

    ev_metrics_rows: list[dict[str, float | str | bool]] = []
    ev_profiles: dict[str, pd.Series] = {}
    for idx, (policy_name, policy_df) in enumerate(artifacts.policy_results.items(), start=1):
        if "ev_charge_kwh" not in policy_df.columns:
            continue
        ev_profile = policy_df["ev_charge_kwh"].to_numpy(dtype=float)
        ev_profiles[policy_name] = policy_df["ev_charge_kwh"]
        verification_df = verify_ev_delivery(ev_profile, event_windows)
        verification_df.to_csv(ev_dir / f"ev_event_verification_policy{idx}.csv", index=False)
        summary = summarize_ev_metrics(verification_df)

        # EV-source attribution:
        # EV charging is part of aggregate load in the bus balance. We attribute source
        # shares proportionally to each timestep's load-supply composition.
        load_kwh = policy_df["load_kwh"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ev_share = np.where(load_kwh > 1e-9, ev_profile / load_kwh, 0.0)
        ev_share = np.clip(ev_share, 0.0, 1.0)
        ev_from_grid_kwh = float(np.sum(policy_df["grid_to_load_kwh"].to_numpy(dtype=float) * ev_share))
        ev_from_battery_kwh = float(np.sum(policy_df["battery_to_load_kwh"].to_numpy(dtype=float) * ev_share))
        ev_from_pv_kwh = float(np.sum(policy_df["pv_to_load_kwh"].to_numpy(dtype=float) * ev_share))

        ev_metrics_rows.append(
            {
                "policy": policy_name,
                **summary,
                "ev_requirements_satisfied": bool(verification_df["window_satisfied"].all()),
                "ev_energy_from_grid_kwh_est": ev_from_grid_kwh,
                "ev_energy_from_battery_kwh_est": ev_from_battery_kwh,
                "ev_energy_from_pv_kwh_est": ev_from_pv_kwh,
                "total_import_cost_gbp": float(policy_df["import_cost_gbp"].sum()),
                "total_export_revenue_gbp": float(policy_df["export_revenue_gbp"].sum()),
                "final_soc_kwh": float(policy_df["soc_kwh"].iloc[-1]),
            }
        )

    ev_metrics_df = pd.DataFrame(ev_metrics_rows)
    ev_metrics_df.to_csv(ev_dir / "ev_extension_metrics.csv", index=False)

    if POLICY_3_NAME in artifacts.policy_results:
        policy_for_daily = POLICY_3_NAME
    else:
        policy_for_daily = list(artifacts.policy_results.keys())[0]
    daily_df = build_daily_ev_required_vs_delivered(
        verify_ev_delivery(artifacts.policy_results[policy_for_daily]["ev_charge_kwh"].to_numpy(dtype=float), event_windows),
        events,
    )
    daily_df.to_csv(ev_dir / "ev_daily_required_vs_delivered.csv", index=False)

    plot_ev_charging_profile(
        summer_data["timestamp"],
        ev_profiles,
        ev_dir / "ev_charging_profile.png",
        timestep_hours=0.5,
    )
    plot_ev_daily_required_vs_delivered(daily_df, ev_dir / "ev_daily_required_vs_delivered.png")

    _print_suite_headline("EV", artifacts)
    print(
        " - discretisation_rule: event-window overlap with each 30-minute interval; "
        "per-step max EV energy = max_power * overlap_hours."
    )
    print(
        " - ev_windows_all_satisfied="
        f"{bool(ev_metrics_df['ev_requirements_satisfied'].all()) if not ev_metrics_df.empty else False}"
    )


def run_heating_scenario(root_dir: Path, results_root: Path, battery: BatteryConfig) -> None:
    """Run heating extension scenario on winter dataset."""
    heating_dir = results_root / "heating"
    heating_dir.mkdir(parents=True, exist_ok=True)

    winter_data = load_smart_home_data(
        _resolve_input_path(root_dir, "smart_home_30min_winter_optional.csv"),
        timestep_hours=0.5,
    )
    heating_cfg = HeatingConfig(cop=3.0)
    thermal_kwh, electrical_heating_kwh = compute_heating_electrical_load(winter_data, heating_cfg, timestep_hours=0.5)
    conversion_check = verify_heating_conversion(thermal_kwh, electrical_heating_kwh, heating_cfg.cop)

    without_heating = run_policy_suite(
        data=winter_data,
        battery=battery,
        results_dir=heating_dir / "without_heating",
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
        ],
        include_optimised_policy=True,
        optimization_config=OptimizationConfig(enforce_final_soc=True, throughput_penalty_gbp_per_kwh=1e-6),
    )
    with_heating = run_policy_suite(
        data=winter_data,
        battery=battery,
        results_dir=heating_dir / "with_heating",
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
        ],
        include_optimised_policy=True,
        optimization_config=OptimizationConfig(enforce_final_soc=True, throughput_penalty_gbp_per_kwh=1e-6),
        additional_load_heuristic_kwh=electrical_heating_kwh,
        additional_load_optim_kwh=electrical_heating_kwh,
    )

    with_heating.comparison_df.to_csv(heating_dir / "summary_metrics.csv", index=False)
    with_heating.savings_df.to_csv(heating_dir / "cost_savings.csv", index=False)

    without_map = without_heating.comparison_df.set_index("policy")
    with_map = with_heating.comparison_df.set_index("policy")
    heating_rows: list[dict[str, float | str]] = []
    for policy in with_map.index:
        if policy not in without_map.index:
            continue
        heating_rows.append(
            {
                "policy": policy,
                "total_thermal_demand_kwh_th": float(np.sum(thermal_kwh)),
                "total_electrical_heating_demand_kwh": float(np.sum(electrical_heating_kwh)),
                "grid_import_without_heating_kwh": float(without_map.loc[policy, "total_grid_import_kwh"]),
                "grid_import_with_heating_kwh": float(with_map.loc[policy, "total_grid_import_kwh"]),
                "grid_export_without_heating_kwh": float(without_map.loc[policy, "total_grid_export_kwh"]),
                "grid_export_with_heating_kwh": float(with_map.loc[policy, "total_grid_export_kwh"]),
                "net_cost_without_heating_gbp": float(without_map.loc[policy, "net_cost_gbp"]),
                "net_cost_with_heating_gbp": float(with_map.loc[policy, "net_cost_gbp"]),
                "net_cost_increase_gbp": float(with_map.loc[policy, "net_cost_gbp"] - without_map.loc[policy, "net_cost_gbp"]),
            }
        )
    heating_metrics_df = pd.DataFrame(heating_rows)
    heating_metrics_df.to_csv(heating_dir / "heating_extension_metrics.csv", index=False)

    plot_heating_load_comparison(
        winter_data["timestamp"],
        winter_data["load_kw"],
        pd.Series(electrical_heating_kwh / 0.5),
        heating_dir / "heating_load_comparison.png",
    )

    _print_suite_headline("HEATING (WITH HEATING LOAD)", with_heating)
    print(
        " - heating_conversion_ok="
        f"{conversion_check['heating_conversion_ok']}, "
        f"max_error_kwh={conversion_check['max_heating_conversion_error_kwh']:.3e}"
    )


def run_forecasting_scenario(root_dir: Path, results_root: Path, summer_data: pd.DataFrame, battery: BatteryConfig) -> None:
    """Run forecasting extension scenario."""
    forecasting_dir = results_root / "forecasting"
    forecasting_dir.mkdir(parents=True, exist_ok=True)

    actual_pv_kw = summer_data["pv_kw"].to_numpy(dtype=float)
    forecast_pv_kw = build_persistence_forecast(actual_pv_kw)
    forecast_metrics = compute_forecast_error_metrics(actual_pv_kw, forecast_pv_kw)
    forecast_metric_check = verify_forecast_metrics(actual_pv_kw, forecast_pv_kw, forecast_metrics)

    forecast_policy = make_forecast_aware_policy(
        forecast_pv_kw=forecast_pv_kw,
        expected_load_kw=summer_data["load_kw"].to_numpy(dtype=float),
        timestep_hours=0.5,
        config=ForecastPolicyConfig(),
    )

    artifacts = run_policy_suite(
        data=summer_data,
        battery=battery,
        results_dir=forecasting_dir,
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
            (POLICY_4_NAME, forecast_policy),
        ],
        include_optimised_policy=False,
    )

    comparison_map = artifacts.comparison_df.set_index("policy")
    impact_vs_policy2 = {
        "forecast_vs_policy2_net_cost_delta_gbp": float(
            comparison_map.loc[POLICY_4_NAME, "net_cost_gbp"] - comparison_map.loc[POLICY_2_NAME, "net_cost_gbp"]
        ),
        "forecast_vs_policy2_grid_import_delta_kwh": float(
            comparison_map.loc[POLICY_4_NAME, "total_grid_import_kwh"]
            - comparison_map.loc[POLICY_2_NAME, "total_grid_import_kwh"]
        ),
        "forecast_vs_policy2_battery_discharge_delta_kwh": float(
            comparison_map.loc[POLICY_4_NAME, "battery_discharge_to_load_kwh"]
            - comparison_map.loc[POLICY_2_NAME, "battery_discharge_to_load_kwh"]
        ),
    }
    forecasting_metrics_df = pd.DataFrame([{**forecast_metrics, **impact_vs_policy2, **forecast_metric_check}])
    forecasting_metrics_df.to_csv(forecasting_dir / "forecasting_extension_metrics.csv", index=False)

    plot_pv_forecast_vs_actual(
        summer_data["timestamp"],
        summer_data["pv_kw"],
        pd.Series(forecast_pv_kw),
        forecasting_dir / "pv_forecast_vs_actual.png",
    )
    plot_pv_forecast_error(
        summer_data["timestamp"],
        summer_data["pv_kw"],
        pd.Series(forecast_pv_kw),
        forecasting_dir / "pv_forecast_error.png",
    )

    _print_suite_headline("FORECASTING", artifacts)
    print(
        " - forecast_metrics: "
        f"MAE={forecast_metrics['pv_forecast_mae_kw']:.3f} kW, "
        f"RMSE={forecast_metrics['pv_forecast_rmse_kw']:.3f} kW, "
        f"metrics_consistent={forecast_metric_check['forecast_metrics_consistent']}"
    )


def run_degradation_scenario(results_root: Path, summer_data: pd.DataFrame, battery: BatteryConfig) -> None:
    """Run degradation extension scenario."""
    degradation_dir = results_root / "degradation"
    degradation_dir.mkdir(parents=True, exist_ok=True)

    degradation_cfg = DegradationConfig(cost_per_kwh_throughput_gbp=0.02)

    without_degradation = run_policy_suite(
        data=summer_data,
        battery=battery,
        results_dir=degradation_dir / "without_degradation",
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
        ],
        include_optimised_policy=True,
        optimization_config=OptimizationConfig(enforce_final_soc=True, throughput_penalty_gbp_per_kwh=1e-6),
    )
    with_degradation = run_policy_suite(
        data=summer_data,
        battery=battery,
        results_dir=degradation_dir / "with_degradation",
        policy_runs=[
            (POLICY_1_NAME, simple_self_consumption_policy),
            (POLICY_2_NAME, tariff_aware_policy),
        ],
        include_optimised_policy=True,
        optimization_config=OptimizationConfig(
            enforce_final_soc=True,
            throughput_penalty_gbp_per_kwh=degradation_cfg.cost_per_kwh_throughput_gbp,
        ),
    )

    degradation_summary_df = add_degradation_columns(
        with_degradation.comparison_df,
        with_degradation.policy_results,
        degradation_cfg,
    )
    degradation_summary_df.to_csv(degradation_dir / "summary_metrics.csv", index=False)
    with_degradation.savings_df.to_csv(degradation_dir / "cost_savings.csv", index=False)

    verification_rows: list[dict[str, float | str | bool]] = []
    for row in degradation_summary_df.itertuples(index=False):
        verification = verify_degradation_cost(
            throughput_kwh=float(row.battery_throughput_kwh),
            degradation_cost_gbp=float(row.degradation_cost_gbp),
            coefficient_gbp_per_kwh=degradation_cfg.cost_per_kwh_throughput_gbp,
        )
        verification_rows.append({"policy": row.policy, **verification})
    degradation_verification_df = pd.DataFrame(verification_rows)
    degradation_verification_df.to_csv(degradation_dir / "degradation_verification.csv", index=False)

    without_map = without_degradation.comparison_df.set_index("policy")
    with_map = with_degradation.comparison_df.set_index("policy")
    dispatch_rows: list[dict[str, float | str]] = []
    for policy_name in with_map.index:
        if policy_name not in without_map.index:
            continue
        throughput_without = compute_battery_throughput_kwh(without_degradation.policy_results[policy_name])
        throughput_with = compute_battery_throughput_kwh(with_degradation.policy_results[policy_name])
        dispatch_rows.append(
            {
                "policy": policy_name,
                "grid_import_without_degradation_kwh": float(without_map.loc[policy_name, "total_grid_import_kwh"]),
                "grid_import_with_degradation_kwh": float(with_map.loc[policy_name, "total_grid_import_kwh"]),
                "battery_discharge_without_degradation_kwh": float(
                    without_map.loc[policy_name, "battery_discharge_to_load_kwh"]
                ),
                "battery_discharge_with_degradation_kwh": float(with_map.loc[policy_name, "battery_discharge_to_load_kwh"]),
                "battery_throughput_without_degradation_kwh": float(throughput_without),
                "battery_throughput_with_degradation_kwh": float(throughput_with),
                "net_cost_without_degradation_objective_gbp": float(without_map.loc[policy_name, "net_cost_gbp"]),
                "net_cost_with_degradation_objective_gbp": float(with_map.loc[policy_name, "net_cost_gbp"]),
            }
        )
    dispatch_comparison_df = pd.DataFrame(dispatch_rows)
    dispatch_comparison_df.to_csv(degradation_dir / "degradation_dispatch_comparison.csv", index=False)

    degradation_plot_df = degradation_summary_df.copy()
    degradation_plot_df["net_cost_without_degradation_gbp"] = degradation_plot_df["net_cost_gbp"]
    plot_degradation_cost_comparison(
        degradation_plot_df[
            [
                "policy",
                "net_cost_without_degradation_gbp",
                "net_cost_with_degradation_gbp",
            ]
        ],
        degradation_dir / "degradation_cost_comparison.png",
    )
    plot_battery_throughput_comparison(
        degradation_summary_df[["policy", "battery_throughput_kwh"]],
        degradation_dir / "degradation_throughput_comparison.png",
    )

    _print_suite_headline("DEGRADATION (WITH DEGRADATION COST)", with_degradation)
    print(
        " - degradation_cost_consistent_for_all_policies="
        f"{bool(degradation_verification_df['degradation_cost_consistent'].all())}"
    )
    if POLICY_3_NAME in dispatch_comparison_df["policy"].values:
        p3_row = dispatch_comparison_df.set_index("policy").loc[POLICY_3_NAME]
        print(
            " - policy3_dispatch_change: "
            f"throughput {p3_row['battery_throughput_without_degradation_kwh']:.2f} -> "
            f"{p3_row['battery_throughput_with_degradation_kwh']:.2f} kWh, "
            f"net_cost {p3_row['net_cost_without_degradation_objective_gbp']:.2f} -> "
            f"{p3_row['net_cost_with_degradation_objective_gbp']:.2f} GBP"
        )


def run_pvsyst_scenario(results_root: Path, summer_data: pd.DataFrame) -> None:
    """Run PVsyst benchmark comparison workflow."""
    pvsyst_dir = results_root / "pvsyst_comparison"
    artifacts = run_pvsyst_comparison(summer_data=summer_data, output_dir=pvsyst_dir, timestep_hours=0.5)

    print("\n[PVSYST COMPARISON]")
    print(f" - python_avg_daily_pv_generation_kwh={artifacts.python_average_daily_pv_generation_kwh:.3f}")
    print(
        " - pvsyst_avg_daily_egrid_kwh="
        f"{artifacts.pvsyst_average_daily_egrid_kwh_reported:.3f} (reported), "
        f"{artifacts.pvsyst_average_daily_egrid_kwh_from_annual:.3f} (from annual hourly totals)"
    )
    print(
        " - normalized_profile_shape: "
        f"rmse={artifacts.normalized_profile_rmse:.3f}, "
        f"corr={artifacts.normalized_profile_correlation:.3f}"
    )
    print(
        " - checks: "
        f"python_hourly_energy_ok={artifacts.checks['python_hourly_aggregation_preserves_total']}, "
        f"pvsyst_annual_total_ok={artifacts.checks['pvsyst_annual_total_matches_reference']}, "
        f"outputs_written_ok={artifacts.checks['plots_written_ok'] and artifacts.checks['markdown_written_ok']}"
    )
    print(
        " - note: benchmark is qualitative because Python uses synthetic summer 30-minute data, "
        "while PVsyst reference is annual hourly London output."
    )


def main() -> None:
    """Run selected Smart Home scenarios."""
    parser = argparse.ArgumentParser(description="Run Smart Home base and extension scenarios.")
    parser.add_argument(
        "--extensions",
        default="all",
        help="Comma-separated list: all,base,ev,heating,forecasting,degradation,pvsyst",
    )
    args = parser.parse_args()
    switches = _parse_extension_switches(args.extensions)

    root_dir = Path(__file__).resolve().parents[2]
    results_root = root_dir / "results" / "smart_home"
    results_root.mkdir(parents=True, exist_ok=True)

    summer_data = load_smart_home_data(
        _resolve_input_path(root_dir, "smart_home_30min_summer.csv"),
        timestep_hours=0.5,
    )
    battery = BatteryConfig(
        capacity_kwh=5.0,
        max_charge_kw=2.5,
        max_discharge_kw=2.5,
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        initial_soc_fraction=0.5,
    )

    print("Smart Home scenario execution started.")
    print(
        "Extensions enabled: "
        f"base={switches.base}, ev={switches.ev}, heating={switches.heating}, "
        f"forecasting={switches.forecasting}, degradation={switches.degradation}, "
        f"pvsyst={switches.pvsyst}"
    )

    if switches.base:
        run_base_scenario(root_dir, results_root, summer_data, battery)
    if switches.ev:
        run_ev_scenario(root_dir, results_root, summer_data, battery)
    if switches.heating:
        run_heating_scenario(root_dir, results_root, battery)
    if switches.forecasting:
        run_forecasting_scenario(root_dir, results_root, summer_data, battery)
    if switches.degradation:
        run_degradation_scenario(results_root, summer_data, battery)
    if switches.pvsyst:
        run_pvsyst_scenario(results_root, summer_data)

    print("\nSmart Home extensions pipeline complete.")


if __name__ == "__main__":
    main()
