"""Optimization-based battery scheduling for Smart Home."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from simulate import BatteryConfig


@dataclass(frozen=True)
class OptimizationConfig:
    """Configuration for the linear optimization model."""

    enforce_final_soc: bool = True
    throughput_penalty_gbp_per_kwh: float = 1e-6


@dataclass(frozen=True)
class EVOptimizationInputs:
    """EV charging constraints mapped to the simulation timestep grid."""

    max_charge_kwh_per_step: np.ndarray
    event_step_indices: list[np.ndarray]
    event_required_kwh: np.ndarray


def _to_float_array(values: pd.Series | list[float] | np.ndarray, n_steps: int, name: str) -> np.ndarray:
    """Convert values to a float array and validate expected length."""
    arr = np.asarray(values, dtype=float)
    if arr.shape[0] != n_steps:
        raise ValueError(f"{name} length must match data length ({n_steps}).")
    return arr


def optimize_cost_min_dispatch(
    data: pd.DataFrame,
    battery: BatteryConfig,
    timestep_hours: float = 0.5,
    config: OptimizationConfig | None = None,
    additional_electrical_load_kwh: pd.Series | list[float] | np.ndarray | None = None,
    ev_inputs: EVOptimizationInputs | None = None,
) -> tuple[pd.DataFrame, dict[str, float | bool | str]]:
    """Solve minimum-cost battery scheduling with linear programming.

    The model uses per-timestep flow variables:
    - PV to load, PV to battery, PV export
    - Grid to load, grid to battery
    - Battery to load
    - State of charge
    - EV charging energy (optional)

    A small throughput penalty can be used to represent degradation cost and to
    discourage unnecessary charge/discharge cycling in this linear formulation.
    """
    cfg = config or OptimizationConfig()

    n_steps = len(data)
    if n_steps == 0:
        raise ValueError("Input data is empty; cannot optimize dispatch.")

    base_load_kwh = data["load_kw"].to_numpy(dtype=float) * timestep_hours
    additional_load_kwh = np.zeros(n_steps, dtype=float)
    if additional_electrical_load_kwh is not None:
        additional_load_kwh = _to_float_array(
            additional_electrical_load_kwh, n_steps, "additional_electrical_load_kwh"
        )

    pv_kwh = data["pv_kw"].to_numpy(dtype=float) * timestep_hours
    import_tariff = data["import_tariff_gbp_per_kwh"].to_numpy(dtype=float)
    export_tariff = data["export_tariff_gbp_per_kwh"].to_numpy(dtype=float)
    non_ev_load_kwh = base_load_kwh + additional_load_kwh

    ev_charge_limit_kwh = np.zeros(n_steps, dtype=float)
    ev_event_step_indices: list[np.ndarray] = []
    ev_event_required_kwh = np.zeros(0, dtype=float)
    if ev_inputs is not None:
        ev_charge_limit_kwh = _to_float_array(
            ev_inputs.max_charge_kwh_per_step, n_steps, "ev_inputs.max_charge_kwh_per_step"
        )
        ev_event_step_indices = [np.asarray(indices, dtype=int) for indices in ev_inputs.event_step_indices]
        ev_event_required_kwh = np.asarray(ev_inputs.event_required_kwh, dtype=float)
        if len(ev_event_step_indices) != len(ev_event_required_kwh):
            raise ValueError("EV event index list and required-energy list must have the same length.")

    eta_c = battery.charge_efficiency
    eta_d = battery.discharge_efficiency
    initial_soc_kwh = battery.initial_soc_kwh
    max_charge_kwh = battery.max_charge_kw * timestep_hours
    max_discharge_kwh = battery.max_discharge_kw * timestep_hours
    # Simple linear approximation to discourage same-step charge/discharge overlap.
    joint_charge_discharge_limit_kwh = max(max_charge_kwh, max_discharge_kwh)

    # Variable blocks (all in kWh per timestep):
    # 0) pv_to_load, 1) pv_to_battery, 2) pv_export,
    # 3) grid_to_load, 4) grid_to_battery, 5) battery_to_load,
    # 6) soc_end_step, 7) ev_charge
    block_size = n_steps
    n_vars = 8 * block_size

    def _sl(block: int) -> slice:
        start = block * block_size
        return slice(start, start + block_size)

    pvl = _sl(0)
    pvb = _sl(1)
    pve = _sl(2)
    g2l = _sl(3)
    g2b = _sl(4)
    b2l = _sl(5)
    soc = _sl(6)
    ev = _sl(7)

    objective = np.zeros(n_vars, dtype=float)
    objective[g2l] = import_tariff
    objective[g2b] = import_tariff
    objective[pve] = -export_tariff
    # Throughput penalty represents degradation and discourages cycling.
    objective[pvb] += cfg.throughput_penalty_gbp_per_kwh
    objective[g2b] += cfg.throughput_penalty_gbp_per_kwh
    objective[b2l] += cfg.throughput_penalty_gbp_per_kwh

    n_ev_events = len(ev_event_step_indices)
    n_eq = (3 * n_steps) + (1 if cfg.enforce_final_soc else 0) + n_ev_events
    a_eq = lil_matrix((n_eq, n_vars), dtype=float)
    b_eq = np.zeros(n_eq, dtype=float)

    # PV split: PV->Load + PV->Battery + PV->Export = PV generation.
    for t in range(n_steps):
        a_eq[t, pvl.start + t] = 1.0
        a_eq[t, pvb.start + t] = 1.0
        a_eq[t, pve.start + t] = 1.0
        b_eq[t] = pv_kwh[t]

    # Load balance: PV->Load + Battery->Load + Grid->Load = Non-EV load + EV charge.
    for t in range(n_steps):
        row = n_steps + t
        a_eq[row, pvl.start + t] = 1.0
        a_eq[row, b2l.start + t] = 1.0
        a_eq[row, g2l.start + t] = 1.0
        a_eq[row, ev.start + t] = -1.0
        b_eq[row] = non_ev_load_kwh[t]

    # SOC dynamics:
    # SOC_t = SOC_{t-1} + eta_c*(PV->Battery + Grid->Battery) - Battery->Load/eta_d
    for t in range(n_steps):
        row = (2 * n_steps) + t
        a_eq[row, pvb.start + t] = eta_c
        a_eq[row, g2b.start + t] = eta_c
        a_eq[row, b2l.start + t] = -1.0 / eta_d
        a_eq[row, soc.start + t] = -1.0
        if t == 0:
            b_eq[row] = -initial_soc_kwh
        else:
            a_eq[row, soc.start + (t - 1)] = 1.0

    next_eq_row = 3 * n_steps
    if cfg.enforce_final_soc:
        a_eq[next_eq_row, soc.start + (n_steps - 1)] = 1.0
        b_eq[next_eq_row] = initial_soc_kwh
        next_eq_row += 1

    # EV delivery constraints by departure:
    # sum(ev_charge within event window) = required_energy.
    for event_idx, step_indices in enumerate(ev_event_step_indices):
        row = next_eq_row + event_idx
        for step in step_indices:
            a_eq[row, ev.start + int(step)] = 1.0
        b_eq[row] = float(ev_event_required_kwh[event_idx])

    # Charge/discharge coupling:
    # (PV->Battery + Grid->Battery) + Battery->Load <= joint limit
    a_ub = lil_matrix((n_steps, n_vars), dtype=float)
    b_ub = np.full(n_steps, joint_charge_discharge_limit_kwh, dtype=float)
    for t in range(n_steps):
        a_ub[t, pvb.start + t] = 1.0
        a_ub[t, g2b.start + t] = 1.0
        a_ub[t, b2l.start + t] = 1.0

    bounds: list[tuple[float | None, float | None]] = []
    bounds.extend([(0.0, None)] * n_steps)  # PV->Load
    bounds.extend([(0.0, max_charge_kwh)] * n_steps)  # PV->Battery
    bounds.extend([(0.0, None)] * n_steps)  # PV->Export
    bounds.extend([(0.0, None)] * n_steps)  # Grid->Load
    bounds.extend([(0.0, max_charge_kwh)] * n_steps)  # Grid->Battery
    bounds.extend([(0.0, max_discharge_kwh)] * n_steps)  # Battery->Load
    bounds.extend([(0.0, battery.capacity_kwh)] * n_steps)  # SOC
    bounds.extend([(0.0, float(ev_charge_limit_kwh[t])) for t in range(n_steps)])  # EV charge

    result = linprog(
        c=objective,
        A_ub=a_ub.tocsr(),
        b_ub=b_ub,
        A_eq=a_eq.tocsr(),
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    x = result.x
    pv_to_load_kwh = x[pvl]
    pv_to_battery_kwh = x[pvb]
    pv_export_kwh = x[pve]
    grid_to_load_kwh = x[g2l]
    grid_to_battery_kwh = x[g2b]
    battery_to_load_kwh = x[b2l]
    soc_kwh = x[soc]
    ev_charge_kwh = x[ev]

    load_kwh = non_ev_load_kwh + ev_charge_kwh
    grid_import_kwh = grid_to_load_kwh + grid_to_battery_kwh
    import_cost_gbp = grid_import_kwh * import_tariff
    export_revenue_gbp = pv_export_kwh * export_tariff
    net_cost_gbp = import_cost_gbp - export_revenue_gbp

    charge_kwh = pv_to_battery_kwh + grid_to_battery_kwh
    charge_power_kw = charge_kwh / timestep_hours
    discharge_power_kw = battery_to_load_kwh / timestep_hours
    ev_charge_power_kw = ev_charge_kwh / timestep_hours

    load_balance_error_kwh = load_kwh - (pv_to_load_kwh + battery_to_load_kwh + grid_to_load_kwh)
    pv_balance_error_kwh = pv_kwh - (pv_to_load_kwh + pv_to_battery_kwh + pv_export_kwh)

    soc_balance_error_kwh = np.zeros(n_steps, dtype=float)
    prev_soc = initial_soc_kwh
    for t in range(n_steps):
        expected_soc = prev_soc + (charge_kwh[t] * eta_c) - (battery_to_load_kwh[t] / eta_d)
        soc_balance_error_kwh[t] = soc_kwh[t] - expected_soc
        prev_soc = soc_kwh[t]

    results_df = pd.DataFrame(
        {
            "timestamp": data["timestamp"].to_numpy(),
            "base_load_kwh": base_load_kwh,
            "additional_electrical_load_kwh": additional_load_kwh,
            "ev_charge_kwh": ev_charge_kwh,
            "ev_charge_power_kw": ev_charge_power_kw,
            "load_kwh": load_kwh,
            "pv_kwh": pv_kwh,
            "import_tariff_gbp_per_kwh": import_tariff,
            "export_tariff_gbp_per_kwh": export_tariff,
            "pv_to_load_kwh": pv_to_load_kwh,
            "pv_to_battery_kwh": pv_to_battery_kwh,
            "battery_to_load_kwh": battery_to_load_kwh,
            "grid_to_load_kwh": grid_to_load_kwh,
            "grid_to_battery_kwh": grid_to_battery_kwh,
            "pv_export_kwh": pv_export_kwh,
            "grid_import_kwh": grid_import_kwh,
            "import_cost_gbp": import_cost_gbp,
            "export_revenue_gbp": export_revenue_gbp,
            "net_cost_gbp": net_cost_gbp,
            "soc_kwh": soc_kwh,
            "charge_power_kw": charge_power_kw,
            "discharge_power_kw": discharge_power_kw,
            "load_balance_error_kwh": load_balance_error_kwh,
            "pv_balance_error_kwh": pv_balance_error_kwh,
            "soc_balance_error_kwh": soc_balance_error_kwh,
        }
    )

    diagnostics: dict[str, float | bool | str] = {
        "solver_success": bool(result.success),
        "solver_status": str(result.message),
        "objective_with_penalty_gbp": float(result.fun),
        "net_cost_gbp": float(net_cost_gbp.sum()),
        "enforce_final_soc": cfg.enforce_final_soc,
        "target_final_soc_kwh": float(initial_soc_kwh),
        "charge_discharge_joint_limit_kwh": float(joint_charge_discharge_limit_kwh),
        "ev_total_energy_delivered_kwh": float(ev_charge_kwh.sum()),
        "ev_constraints_active": bool(ev_inputs is not None),
    }
    return results_df, diagnostics
