"""Dispatch policies for Smart Home battery operation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TariffThresholds:
    """Thresholds used by the tariff-aware dispatch policy."""

    very_low_import_tariff: float
    high_import_tariff: float
    reserve_soc_fraction: float = 0.02
    low_tariff_charge_target_soc_fraction: float = 0.2


@dataclass(frozen=True)
class PolicyDecision:
    """Battery dispatch decision for one timestep."""

    discharge_request_kwh: float = 0.0
    grid_charge_request_kwh: float = 0.0


def derive_tariff_thresholds(import_tariff: pd.Series) -> TariffThresholds:
    """Derive low/high import tariff thresholds from the dataset."""
    return TariffThresholds(
        very_low_import_tariff=float(import_tariff.quantile(0.01)),
        high_import_tariff=float(import_tariff.quantile(0.80)),
    )


def simple_self_consumption_policy(
    *,
    remaining_load_kwh: float,
    soc_fraction: float,
    import_tariff: float,
    export_tariff: float,
    thresholds: TariffThresholds,
    max_step_charge_kwh: float,
) -> PolicyDecision:
    """Discharge battery to cover remaining load; never grid-charge battery."""
    del soc_fraction, import_tariff, export_tariff, thresholds, max_step_charge_kwh
    return PolicyDecision(discharge_request_kwh=max(0.0, remaining_load_kwh), grid_charge_request_kwh=0.0)


def tariff_aware_policy(
    *,
    remaining_load_kwh: float,
    soc_fraction: float,
    import_tariff: float,
    export_tariff: float,
    thresholds: TariffThresholds,
    max_step_charge_kwh: float,
) -> PolicyDecision:
    """Conservative tariff heuristic with self-consumption as the baseline."""
    del export_tariff

    # Expensive import period: use battery first (if available) to avoid costly imports.
    if import_tariff >= thresholds.high_import_tariff:
        return PolicyDecision(discharge_request_kwh=max(0.0, remaining_load_kwh), grid_charge_request_kwh=0.0)

    # Very cheap period: allow limited grid charging only when SOC is genuinely low.
    if (
        import_tariff <= thresholds.very_low_import_tariff
        and soc_fraction < thresholds.low_tariff_charge_target_soc_fraction
    ):
        return PolicyDecision(discharge_request_kwh=0.0, grid_charge_request_kwh=max_step_charge_kwh)

    # Default behavior follows self-consumption, but hold a small reserve for high-price windows.
    if soc_fraction > thresholds.reserve_soc_fraction:
        return PolicyDecision(discharge_request_kwh=max(0.0, remaining_load_kwh), grid_charge_request_kwh=0.0)

    # If SOC is near reserve in non-expensive periods, avoid unnecessary cycling.
    return PolicyDecision(discharge_request_kwh=0.0, grid_charge_request_kwh=0.0)
