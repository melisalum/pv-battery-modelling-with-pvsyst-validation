"""EV integration utilities for Smart Home."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from optimize import EVOptimizationInputs


@dataclass(frozen=True)
class EVEventWindow:
    """EV event mapped to the simulation timestep grid."""

    event_id: int
    arrival_time: pd.Timestamp
    departure_time: pd.Timestamp
    required_energy_kwh: float
    max_charge_power_kw: float
    step_indices: np.ndarray
    step_max_energy_kwh: np.ndarray


def load_ev_events(csv_path: Path | str) -> pd.DataFrame:
    """Load EV events and parse timestamps."""
    events = pd.read_csv(csv_path).copy()
    required_columns = {"arrival_time", "departure_time", "required_energy_kwh", "max_charge_power_kw"}
    missing_columns = required_columns.difference(events.columns)
    if missing_columns:
        raise ValueError(f"Missing EV event columns: {sorted(missing_columns)}")

    events["arrival_time"] = pd.to_datetime(events["arrival_time"], errors="raise")
    events["departure_time"] = pd.to_datetime(events["departure_time"], errors="raise")
    events["required_energy_kwh"] = pd.to_numeric(events["required_energy_kwh"], errors="raise")
    events["max_charge_power_kw"] = pd.to_numeric(events["max_charge_power_kw"], errors="raise")
    events = events.sort_values("arrival_time").reset_index(drop=True)

    if (events["required_energy_kwh"] < 0.0).any():
        raise ValueError("EV required_energy_kwh must be non-negative.")
    if (events["max_charge_power_kw"] < 0.0).any():
        raise ValueError("EV max_charge_power_kw must be non-negative.")
    if (events["departure_time"] <= events["arrival_time"]).any():
        raise ValueError("Each EV event departure_time must be after arrival_time.")

    return events


def _interval_overlap_hours(
    start_a: pd.Timestamp,
    end_a: pd.Timestamp,
    start_b: pd.Timestamp,
    end_b: pd.Timestamp,
) -> float:
    """Compute overlap duration between two half-open intervals in hours."""
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)
    if overlap_end <= overlap_start:
        return 0.0
    return float((overlap_end - overlap_start).total_seconds() / 3600.0)


def map_ev_events_to_timesteps(
    timestamps: pd.Series,
    events: pd.DataFrame,
    timestep_hours: float,
) -> list[EVEventWindow]:
    """Map EV events to timestep windows using overlap-based discretisation.

    Discretisation rule:
    - The simulation uses half-open timestep intervals [t, t + dt).
    - EV availability uses half-open event intervals [arrival, departure).
    - A timestep contributes charging capacity proportional to overlap duration.
      max_energy_this_step = max_charge_power_kw * overlap_hours.
    """
    interval_starts = pd.to_datetime(timestamps).reset_index(drop=True)
    interval_ends = interval_starts + pd.to_timedelta(timestep_hours, unit="h")

    event_windows: list[EVEventWindow] = []
    for event_id, event in events.iterrows():
        per_step_capacity: list[float] = []
        per_step_indices: list[int] = []

        for step_idx, (step_start, step_end) in enumerate(zip(interval_starts, interval_ends)):
            overlap_hours = _interval_overlap_hours(
                step_start,
                step_end,
                event["arrival_time"],
                event["departure_time"],
            )
            if overlap_hours > 0.0:
                per_step_indices.append(step_idx)
                per_step_capacity.append(float(event["max_charge_power_kw"]) * overlap_hours)

        event_windows.append(
            EVEventWindow(
                event_id=int(event_id),
                arrival_time=pd.Timestamp(event["arrival_time"]),
                departure_time=pd.Timestamp(event["departure_time"]),
                required_energy_kwh=float(event["required_energy_kwh"]),
                max_charge_power_kw=float(event["max_charge_power_kw"]),
                step_indices=np.asarray(per_step_indices, dtype=int),
                step_max_energy_kwh=np.asarray(per_step_capacity, dtype=float),
            )
        )

    return event_windows


def build_heuristic_ev_profile(
    event_windows: list[EVEventWindow],
    n_steps: int,
    tolerance: float = 1e-6,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build a deadline-feasible EV charging profile for heuristic simulations.

    The heuristic allocates the *minimum* energy needed each timestep to remain
    feasible by departure (latest-feasible scheduling).
    """
    profile_kwh = np.zeros(n_steps, dtype=float)
    summary_rows: list[dict[str, float | int | str]] = []

    for event in event_windows:
        caps = event.step_max_energy_kwh.copy()
        event_charge = np.zeros_like(caps)
        remaining = float(event.required_energy_kwh)

        for local_idx in range(len(caps)):
            future_cap = float(caps[(local_idx + 1) :].sum())
            required_now = max(0.0, remaining - future_cap)
            charge_now = min(caps[local_idx], required_now)
            event_charge[local_idx] = charge_now
            remaining -= charge_now

        delivered = float(event_charge.sum())
        unmet = max(0.0, float(event.required_energy_kwh) - delivered)
        satisfied = unmet <= tolerance

        if len(event.step_indices) > 0:
            profile_kwh[event.step_indices] += event_charge

        summary_rows.append(
            {
                "event_id": int(event.event_id),
                "arrival_time": str(event.arrival_time),
                "departure_time": str(event.departure_time),
                "required_energy_kwh": float(event.required_energy_kwh),
                "delivered_energy_kwh": delivered,
                "unmet_energy_kwh": unmet,
                "window_satisfied": bool(satisfied),
                "window_capacity_kwh": float(caps.sum()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return profile_kwh, summary_df


def build_ev_optimization_inputs(event_windows: list[EVEventWindow], n_steps: int) -> EVOptimizationInputs:
    """Build EV constraints for the LP optimizer."""
    max_charge_kwh_per_step = np.zeros(n_steps, dtype=float)
    event_step_indices: list[np.ndarray] = []
    event_required_kwh: list[float] = []

    for event in event_windows:
        max_charge_kwh_per_step[event.step_indices] += event.step_max_energy_kwh
        event_step_indices.append(event.step_indices.astype(int))
        event_required_kwh.append(float(event.required_energy_kwh))

    return EVOptimizationInputs(
        max_charge_kwh_per_step=max_charge_kwh_per_step,
        event_step_indices=event_step_indices,
        event_required_kwh=np.asarray(event_required_kwh, dtype=float),
    )


def verify_ev_delivery(
    ev_charge_profile_kwh: np.ndarray,
    event_windows: list[EVEventWindow],
    tolerance: float = 1e-6,
) -> pd.DataFrame:
    """Verify EV energy delivery by departure for each event."""
    rows: list[dict[str, float | int | bool]] = []
    for event in event_windows:
        delivered = float(ev_charge_profile_kwh[event.step_indices].sum()) if len(event.step_indices) > 0 else 0.0
        unmet = max(0.0, float(event.required_energy_kwh) - delivered)
        rows.append(
            {
                "event_id": int(event.event_id),
                "required_energy_kwh": float(event.required_energy_kwh),
                "delivered_energy_kwh": delivered,
                "unmet_energy_kwh": unmet,
                "window_satisfied": bool(unmet <= tolerance),
            }
        )
    return pd.DataFrame(rows)


def summarize_ev_metrics(verification_df: pd.DataFrame) -> dict[str, float]:
    """Aggregate EV extension metrics."""
    total_required = float(verification_df["required_energy_kwh"].sum())
    total_delivered = float(verification_df["delivered_energy_kwh"].sum())
    total_unmet = float(verification_df["unmet_energy_kwh"].sum())
    n_satisfied = int(verification_df["window_satisfied"].sum())
    n_total = int(len(verification_df))
    return {
        "total_ev_energy_required_kwh": total_required,
        "total_ev_energy_delivered_kwh": total_delivered,
        "total_ev_energy_unmet_kwh": total_unmet,
        "charging_windows_satisfied": float(n_satisfied),
        "charging_windows_total": float(n_total),
    }


def build_daily_ev_required_vs_delivered(verification_df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Build daily required-vs-delivered EV energy summary."""
    daily = verification_df.copy()
    daily["day"] = pd.to_datetime(events["departure_time"]).dt.date.values
    grouped = daily.groupby("day", as_index=False)[["required_energy_kwh", "delivered_energy_kwh"]].sum()
    grouped["unmet_energy_kwh"] = grouped["required_energy_kwh"] - grouped["delivered_energy_kwh"]
    return grouped
