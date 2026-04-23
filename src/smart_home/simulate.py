"""Core simulation engine for smart home energy flows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from policies import PolicyDecision, TariffThresholds


@dataclass(frozen=True)
class BatteryConfig:
    """Battery parameters for simulation."""

    capacity_kwh: float = 5.0
    max_charge_kw: float = 2.5
    max_discharge_kw: float = 2.5
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    initial_soc_fraction: float = 0.5

    @property
    def initial_soc_kwh(self) -> float:
        """Initial battery state of charge in kWh."""
        return self.capacity_kwh * self.initial_soc_fraction


PolicyFn = Callable[..., PolicyDecision]


def _limit_charge_energy(
    requested_energy_kwh: float,
    soc_kwh: float,
    battery: BatteryConfig,
    timestep_hours: float,
) -> float:
    """Limit charging energy by charge power and remaining storage capacity."""
    if requested_energy_kwh <= 0.0:
        return 0.0
    max_by_power = battery.max_charge_kw * timestep_hours
    max_by_capacity_input = (battery.capacity_kwh - soc_kwh) / battery.charge_efficiency
    return max(0.0, min(requested_energy_kwh, max_by_power, max_by_capacity_input))


def _limit_discharge_energy(
    requested_energy_kwh: float,
    soc_kwh: float,
    battery: BatteryConfig,
    timestep_hours: float,
) -> float:
    """Limit discharge energy delivered to load by power and SOC."""
    if requested_energy_kwh <= 0.0:
        return 0.0
    max_by_power = battery.max_discharge_kw * timestep_hours
    max_by_soc_output = soc_kwh * battery.discharge_efficiency
    return max(0.0, min(requested_energy_kwh, max_by_power, max_by_soc_output))


def simulate_policy(
    data: pd.DataFrame,
    battery: BatteryConfig,
    policy_fn: PolicyFn,
    thresholds: TariffThresholds,
    timestep_hours: float = 0.5,
    enforce_final_soc: bool = False,
    final_soc_target_kwh: float | None = None,
    terminal_enforcement_steps: int = 4,
    additional_electrical_load_kwh: pd.Series | list[float] | None = None,
) -> pd.DataFrame:
    """Simulate battery dispatch against smart-home PV/load data.

    When ``enforce_final_soc`` is enabled, a lightweight terminal controller is
    applied in the last ``terminal_enforcement_steps`` timesteps to ensure the
    simulation finishes at ``final_soc_target_kwh`` (defaults to initial SOC).
    """
    if enforce_final_soc and final_soc_target_kwh is None:
        final_soc_target_kwh = battery.initial_soc_kwh

    n_steps = len(data)
    extra_load_kwh = [0.0] * n_steps
    if additional_electrical_load_kwh is not None:
        if len(additional_electrical_load_kwh) != n_steps:
            raise ValueError("additional_electrical_load_kwh length must match data length.")
        extra_load_kwh = [float(value) for value in additional_electrical_load_kwh]

    soc_kwh = battery.initial_soc_kwh
    max_step_charge_kwh = battery.max_charge_kw * timestep_hours
    max_step_discharge_kwh = battery.max_discharge_kw * timestep_hours
    max_step_soc_increase_kwh = max_step_charge_kwh * battery.charge_efficiency
    max_step_soc_decrease_kwh = max_step_discharge_kwh / battery.discharge_efficiency

    records: list[dict[str, float | pd.Timestamp]] = []

    for idx, row in enumerate(data.itertuples(index=False)):
        base_load_kwh = float(row.load_kw) * timestep_hours
        additional_load_kwh = extra_load_kwh[idx]
        load_kwh = base_load_kwh + additional_load_kwh
        pv_kwh = float(row.pv_kw) * timestep_hours

        soc_start_kwh = soc_kwh

        pv_to_load_kwh = min(pv_kwh, load_kwh)
        remaining_load_kwh = load_kwh - pv_to_load_kwh
        pv_surplus_kwh = pv_kwh - pv_to_load_kwh

        pv_to_battery_kwh = _limit_charge_energy(
            requested_energy_kwh=pv_surplus_kwh,
            soc_kwh=soc_kwh,
            battery=battery,
            timestep_hours=timestep_hours,
        )
        soc_kwh += pv_to_battery_kwh * battery.charge_efficiency
        pv_surplus_kwh -= pv_to_battery_kwh

        decision = policy_fn(
            remaining_load_kwh=remaining_load_kwh,
            soc_fraction=(soc_kwh / battery.capacity_kwh),
            import_tariff=float(row.import_tariff_gbp_per_kwh),
            export_tariff=float(row.export_tariff_gbp_per_kwh),
            thresholds=thresholds,
            max_step_charge_kwh=max_step_charge_kwh,
        )

        if enforce_final_soc and final_soc_target_kwh is not None:
            remaining_steps = n_steps - idx
            if remaining_steps <= terminal_enforcement_steps:
                soc_gap_kwh = final_soc_target_kwh - soc_kwh

                if soc_gap_kwh > 0.0:
                    # Ensure sufficient charging progress so the target SOC is reachable.
                    max_future_soc_increase = (remaining_steps - 1) * max_step_soc_increase_kwh
                    required_soc_increase_now = max(0.0, soc_gap_kwh - max_future_soc_increase)
                    required_grid_charge_now_kwh = required_soc_increase_now / battery.charge_efficiency
                    decision = PolicyDecision(
                        discharge_request_kwh=0.0,
                        grid_charge_request_kwh=max(
                            decision.grid_charge_request_kwh,
                            required_grid_charge_now_kwh,
                        ),
                    )
                elif soc_gap_kwh < 0.0:
                    # If above target near the horizon, progressively discharge toward target.
                    max_future_soc_decrease = (remaining_steps - 1) * max_step_soc_decrease_kwh
                    required_soc_decrease_now = max(0.0, (-soc_gap_kwh) - max_future_soc_decrease)
                    required_discharge_now_kwh = required_soc_decrease_now * battery.discharge_efficiency
                    decision = PolicyDecision(
                        discharge_request_kwh=max(
                            decision.discharge_request_kwh,
                            required_discharge_now_kwh,
                        ),
                        grid_charge_request_kwh=0.0,
                    )

        battery_to_load_kwh = _limit_discharge_energy(
            requested_energy_kwh=min(decision.discharge_request_kwh, remaining_load_kwh),
            soc_kwh=soc_kwh,
            battery=battery,
            timestep_hours=timestep_hours,
        )
        soc_kwh -= battery_to_load_kwh / battery.discharge_efficiency
        remaining_load_kwh -= battery_to_load_kwh

        grid_to_load_kwh = max(0.0, remaining_load_kwh)

        grid_charge_request_kwh = max(0.0, decision.grid_charge_request_kwh)
        # Prevent simultaneous grid-charging and discharging in one timestep.
        if battery_to_load_kwh > 0.0:
            grid_charge_request_kwh = 0.0

        # Enforce a single total charge power limit across PV and grid charging.
        remaining_charge_headroom_kwh = max(0.0, max_step_charge_kwh - pv_to_battery_kwh)
        grid_charge_request_kwh = min(grid_charge_request_kwh, remaining_charge_headroom_kwh)

        grid_to_battery_kwh = _limit_charge_energy(
            requested_energy_kwh=grid_charge_request_kwh,
            soc_kwh=soc_kwh,
            battery=battery,
            timestep_hours=timestep_hours,
        )
        soc_kwh += grid_to_battery_kwh * battery.charge_efficiency

        pv_export_kwh = max(0.0, pv_surplus_kwh)
        grid_import_kwh = grid_to_load_kwh + grid_to_battery_kwh

        import_cost_gbp = grid_import_kwh * float(row.import_tariff_gbp_per_kwh)
        export_revenue_gbp = pv_export_kwh * float(row.export_tariff_gbp_per_kwh)

        charge_power_kw = (pv_to_battery_kwh + grid_to_battery_kwh) / timestep_hours
        discharge_power_kw = battery_to_load_kwh / timestep_hours

        load_balance_error_kwh = load_kwh - (
            pv_to_load_kwh + battery_to_load_kwh + grid_to_load_kwh
        )
        pv_balance_error_kwh = pv_kwh - (pv_to_load_kwh + pv_to_battery_kwh + pv_export_kwh)
        soc_balance_error_kwh = soc_kwh - (
            soc_start_kwh
            + (pv_to_battery_kwh + grid_to_battery_kwh) * battery.charge_efficiency
            - battery_to_load_kwh / battery.discharge_efficiency
        )

        records.append(
            {
                "timestamp": row.timestamp,
                "base_load_kwh": base_load_kwh,
                "additional_electrical_load_kwh": additional_load_kwh,
                "load_kwh": load_kwh,
                "pv_kwh": pv_kwh,
                "import_tariff_gbp_per_kwh": float(row.import_tariff_gbp_per_kwh),
                "export_tariff_gbp_per_kwh": float(row.export_tariff_gbp_per_kwh),
                "pv_to_load_kwh": pv_to_load_kwh,
                "pv_to_battery_kwh": pv_to_battery_kwh,
                "battery_to_load_kwh": battery_to_load_kwh,
                "grid_to_load_kwh": grid_to_load_kwh,
                "grid_to_battery_kwh": grid_to_battery_kwh,
                "pv_export_kwh": pv_export_kwh,
                "grid_import_kwh": grid_import_kwh,
                "import_cost_gbp": import_cost_gbp,
                "export_revenue_gbp": export_revenue_gbp,
                "net_cost_gbp": import_cost_gbp - export_revenue_gbp,
                "soc_kwh": soc_kwh,
                "charge_power_kw": charge_power_kw,
                "discharge_power_kw": discharge_power_kw,
                "load_balance_error_kwh": load_balance_error_kwh,
                "pv_balance_error_kwh": pv_balance_error_kwh,
                "soc_balance_error_kwh": soc_balance_error_kwh,
            }
        )

    return pd.DataFrame.from_records(records)
