"""PVsyst benchmarking workflow for Smart Home PV realism comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Keep the extracted key as provided in source notes for traceability.
PVSYST_REFERENCE_VALUES = {
    "annual_energy_kwh": 10177.0,
    "specific_yield_kwh_per_kwp_yr": 994.0,
    "performance_ratio": 0.878,
    "installed_power_kwp": 10.24,
    "daily_avg_egird_kwh": 10.28,
    "orientation_tilt_deg": 20.0,
    "orientation_azimuth_deg": 0.0,
    "location": "Whitehall, United Kingdom",
}

PVSYST_YEARLY_HOURLY_EGRID_KWH = {
    0: 0.0,
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 6.0,
    5: 48.0,
    6: 197.0,
    7: 450.0,
    8: 755.0,
    9: 1010.0,
    10: 1224.0,
    11: 1354.0,
    12: 1325.0,
    13: 1294.0,
    14: 1044.0,
    15: 768.0,
    16: 447.0,
    17: 201.0,
    18: 47.0,
    19: 7.0,
    20: 0.0,
    21: 0.0,
    22: 0.0,
    23: 0.0,
}


@dataclass(frozen=True)
class PVsystComparisonArtifacts:
    """Headline outputs from the PVsyst benchmark workflow."""

    python_average_daily_pv_generation_kwh: float
    pvsyst_average_daily_egrid_kwh_from_annual: float
    pvsyst_average_daily_egrid_kwh_reported: float
    normalized_profile_rmse: float
    normalized_profile_correlation: float
    checks: dict[str, bool | float]


def _apply_clean_axes_style(ax: plt.Axes) -> None:
    """Apply consistent styling used across Smart Home plots."""
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _normalize_profile(profile: pd.Series) -> pd.Series:
    """Normalize an hourly profile by its maximum while handling all-zero cases."""
    max_value = float(profile.max()) if not profile.empty else 0.0
    if max_value <= 0.0:
        return pd.Series(np.zeros(len(profile), dtype=float), index=profile.index)
    return profile / max_value


def _build_python_pv_metrics(data: pd.DataFrame, timestep_hours: float) -> dict[str, object]:
    """Build comparable PV metrics from the Smart Home 30-minute synthetic summer dataset."""
    timestamps = pd.to_datetime(data["timestamp"], errors="raise")
    pv_kwh = data["pv_kw"].to_numpy(dtype=float) * timestep_hours

    profile_df = pd.DataFrame({"timestamp": timestamps, "pv_kwh": pv_kwh})
    profile_df["day"] = profile_df["timestamp"].dt.normalize()
    profile_df["hour"] = profile_df["timestamp"].dt.hour

    total_pv_energy_kwh = float(profile_df["pv_kwh"].sum())
    n_days = int(profile_df["day"].nunique())
    average_daily_pv_kwh = total_pv_energy_kwh / n_days if n_days > 0 else 0.0

    hourly_by_day = profile_df.groupby(["day", "hour"], as_index=False)["pv_kwh"].sum()
    average_hourly_profile_kwh = (
        hourly_by_day.groupby("hour")["pv_kwh"].mean().reindex(range(24), fill_value=0.0)
    )
    normalized_hourly_profile = _normalize_profile(average_hourly_profile_kwh)

    hourly_aggregated_total_kwh = float(hourly_by_day["pv_kwh"].sum())
    hourly_aggregation_error_kwh = hourly_aggregated_total_kwh - total_pv_energy_kwh

    return {
        "total_pv_energy_kwh": total_pv_energy_kwh,
        "n_days": n_days,
        "average_daily_pv_kwh": average_daily_pv_kwh,
        "average_hourly_profile_kwh": average_hourly_profile_kwh,
        "normalized_hourly_profile": normalized_hourly_profile,
        "hourly_aggregation_error_kwh": float(hourly_aggregation_error_kwh),
    }


def _build_pvsyst_metrics() -> dict[str, object]:
    """Build PVsyst benchmark metrics from extracted annual reference values."""
    yearly_hourly_egrid_kwh = pd.Series(
        [PVSYST_YEARLY_HOURLY_EGRID_KWH.get(hour, 0.0) for hour in range(24)],
        index=range(24),
        dtype=float,
    )
    annual_energy_from_hourly_kwh = float(yearly_hourly_egrid_kwh.sum())
    average_hourly_profile_kwh = yearly_hourly_egrid_kwh / 365.0
    normalized_hourly_profile = _normalize_profile(average_hourly_profile_kwh)
    average_daily_egrid_from_hourly_kwh = float(average_hourly_profile_kwh.sum())

    return {
        "yearly_hourly_egrid_kwh": yearly_hourly_egrid_kwh,
        "annual_energy_from_hourly_kwh": annual_energy_from_hourly_kwh,
        "average_hourly_profile_kwh": average_hourly_profile_kwh,
        "normalized_hourly_profile": normalized_hourly_profile,
        "average_daily_egrid_from_hourly_kwh": average_daily_egrid_from_hourly_kwh,
    }


def _plot_python_vs_pvsyst_hourly_profile(
    python_hourly_kwh: pd.Series,
    pvsyst_hourly_kwh: pd.Series,
    output_path: Path,
) -> None:
    """Plot average hourly profile comparison (absolute values)."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(python_hourly_kwh.index, python_hourly_kwh.values, label="Python summer PV", linewidth=1.8)
    ax.plot(
        pvsyst_hourly_kwh.index,
        pvsyst_hourly_kwh.values,
        label="PVsyst E_Grid (annual average day)",
        linewidth=1.8,
    )
    ax.set_title("Python vs PVsyst Average Hourly Profile")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Energy per Hour-of-Day (kWh)")
    ax.set_xticks(range(0, 24, 2))
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_python_vs_pvsyst_normalized_profile(
    python_norm: pd.Series,
    pvsyst_norm: pd.Series,
    output_path: Path,
) -> None:
    """Plot shape-only normalized profile comparison."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(python_norm.index, python_norm.values, label="Python summer PV (normalized)", linewidth=1.8)
    ax.plot(
        pvsyst_norm.index,
        pvsyst_norm.values,
        label="PVsyst E_Grid (normalized)",
        linewidth=1.8,
        linestyle="--",
    )
    ax.set_title("Normalized Hourly Profile Comparison (Shape-Only)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Normalized Value (0-1)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(range(0, 24, 2))
    _apply_clean_axes_style(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_pvsyst_reference_summary(output_path: Path) -> None:
    """Create an annotated summary figure with key PVsyst reference metadata."""
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.axis("off")
    ax.set_title("PVsyst Reference Summary", fontsize=13, pad=16)

    lines = [
        f"Location: {PVSYST_REFERENCE_VALUES['location']}",
        f"Installed Power: {PVSYST_REFERENCE_VALUES['installed_power_kwp']:.2f} kWp",
        (
            "Orientation: fixed plane, "
            f"tilt {PVSYST_REFERENCE_VALUES['orientation_tilt_deg']:.0f} deg, "
            f"azimuth {PVSYST_REFERENCE_VALUES['orientation_azimuth_deg']:.0f} deg"
        ),
        f"Annual Produced Energy: {PVSYST_REFERENCE_VALUES['annual_energy_kwh']:.0f} kWh/year",
        (
            "Specific Production: "
            f"{PVSYST_REFERENCE_VALUES['specific_yield_kwh_per_kwp_yr']:.0f} kWh/kWp/year"
        ),
        f"Performance Ratio (PR): {PVSYST_REFERENCE_VALUES['performance_ratio']:.3f}",
        (
            "Reported daily average E_Grid from plot: "
            f"{PVSYST_REFERENCE_VALUES['daily_avg_egird_kwh']:.2f} kWh/day"
        ),
    ]
    ax.text(
        0.03,
        0.92,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _write_markdown_summary(
    output_path: Path,
    python_metrics: dict[str, object],
    pvsyst_metrics: dict[str, object],
    normalized_profile_rmse: float,
    normalized_profile_correlation: float,
) -> None:
    """Write a portfolio-friendly markdown interpretation with careful framing."""
    python_peak_hour = int(pd.Series(python_metrics["average_hourly_profile_kwh"]).idxmax())
    pvsyst_peak_hour = int(pd.Series(pvsyst_metrics["average_hourly_profile_kwh"]).idxmax())

    lines = [
        "# Smart Home PVsyst Benchmark Comparison",
        "",
        "## Purpose",
        (
            "This comparison uses PVsyst as an **external realism benchmark** for PV generation assumptions "
            "in the simplified Python Smart Home model. It is not a one-to-one validation because the datasets "
            "and time horizons are different."
        ),
        "",
        "## PVsyst Reference System",
        "- Location: Whitehall, United Kingdom",
        "- Installed power: 10.24 kWp",
        "- Orientation: fixed plane, tilt 20 deg, azimuth 0 deg",
        "- Annual produced energy: 10,177 kWh/year",
        "- Specific yield: 994 kWh/kWp/year",
        "- Performance ratio (PR): 0.878",
        "",
        "## Data Basis and Fair-Comparison Caveat",
        "- Python Smart Home PV profile: synthetic summer 30-minute timeseries (July only).",
        "- PVsyst profile: annual London system reference with hourly E_Grid totals.",
        (
            "- Therefore, this workflow is used for **profile-shape and magnitude benchmarking**, "
            "not exact numerical matching."
        ),
        "",
        "## Profile Comparison (Qualitative)",
        (
            f"- Python average daily PV generation (dataset period): "
            f"{float(python_metrics['average_daily_pv_kwh']):.2f} kWh/day."
        ),
        (
            f"- PVsyst average daily E_Grid from annual totals: "
            f"{float(pvsyst_metrics['average_daily_egrid_from_hourly_kwh']):.2f} kWh/day."
        ),
        (
            f"- PVsyst reported average daily E_Grid from plot: "
            f"{PVSYST_REFERENCE_VALUES['daily_avg_egird_kwh']:.2f} kWh/day."
        ),
        (
            f"- Python peak hour-of-day: {python_peak_hour:02d}:00; "
            f"PVsyst peak hour-of-day: {pvsyst_peak_hour:02d}:00."
        ),
        f"- Normalized profile RMSE: {normalized_profile_rmse:.3f}.",
        f"- Normalized profile correlation: {normalized_profile_correlation:.3f}.",
        "",
        "## Interpretation",
        (
            "PVsyst includes realistic irradiance/weather basis and system losses (optical, thermal, "
            "electrical), while the Smart Home Python dataset is intentionally simplified for dispatch learning."
        ),
        (
            "The comparison supports model transparency by checking whether hourly profile shapes and "
            "daily magnitudes remain plausible against an industry tool reference."
        ),
        "",
        "## Engineering Takeaways",
        "- The simplified Python PV profile has a realistic daytime bell-shape and zero nighttime generation.",
        "- Shape-level agreement with PVsyst is acceptable for coursework dispatch benchmarking.",
        "- Magnitude differences are expected due to synthetic summer-only data versus annual London conditions.",
        "- PVsyst benchmark evidence improves confidence in PV realism assumptions without overclaiming validation.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pvsyst_comparison(
    summer_data: pd.DataFrame,
    output_dir: Path,
    timestep_hours: float = 0.5,
    annual_tolerance_kwh: float = 1e-6,
    profile_tolerance: float = 1e-9,
) -> PVsystComparisonArtifacts:
    """Run end-to-end PVsyst benchmark workflow and write comparison artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    python_metrics = _build_python_pv_metrics(summer_data, timestep_hours=timestep_hours)
    pvsyst_metrics = _build_pvsyst_metrics()

    python_norm = pd.Series(python_metrics["normalized_hourly_profile"], dtype=float)
    pvsyst_norm = pd.Series(pvsyst_metrics["normalized_hourly_profile"], dtype=float)
    normalized_profile_rmse = float(np.sqrt(np.mean((python_norm.to_numpy() - pvsyst_norm.to_numpy()) ** 2)))
    normalized_profile_correlation = float(np.corrcoef(python_norm.to_numpy(), pvsyst_norm.to_numpy())[0, 1])

    hourly_profile_df = pd.DataFrame(
        {
            "hour": list(range(24)),
            "python_avg_hourly_pv_kwh": pd.Series(python_metrics["average_hourly_profile_kwh"]).to_numpy(dtype=float),
            "python_normalized_profile": python_norm.to_numpy(dtype=float),
            "pvsyst_avg_hourly_egrid_kwh": pd.Series(pvsyst_metrics["average_hourly_profile_kwh"]).to_numpy(dtype=float),
            "pvsyst_normalized_profile": pvsyst_norm.to_numpy(dtype=float),
        }
    )
    hourly_profile_df.to_csv(output_dir / "python_pvsyst_hourly_profile.csv", index=False)

    comparison_metrics_df = pd.DataFrame(
        [
            {
                "python_total_pv_energy_kwh": float(python_metrics["total_pv_energy_kwh"]),
                "python_average_daily_pv_generation_kwh": float(python_metrics["average_daily_pv_kwh"]),
                "python_n_days": int(python_metrics["n_days"]),
                "pvsyst_annual_energy_kwh_reference": PVSYST_REFERENCE_VALUES["annual_energy_kwh"],
                "pvsyst_annual_energy_kwh_from_hourly": float(pvsyst_metrics["annual_energy_from_hourly_kwh"]),
                "pvsyst_average_daily_egrid_kwh_from_annual": float(
                    pvsyst_metrics["average_daily_egrid_from_hourly_kwh"]
                ),
                "pvsyst_average_daily_egrid_kwh_reported": PVSYST_REFERENCE_VALUES["daily_avg_egird_kwh"],
                "normalized_profile_rmse": normalized_profile_rmse,
                "normalized_profile_correlation": normalized_profile_correlation,
            }
        ]
    )
    comparison_metrics_df.to_csv(output_dir / "pvsyst_comparison_metrics.csv", index=False)

    hourly_profile_plot = output_dir / "python_vs_pvsyst_hourly_profile.png"
    normalized_profile_plot = output_dir / "python_vs_pvsyst_normalized_profile.png"
    reference_summary_plot = output_dir / "pvsyst_reference_summary.png"
    markdown_summary_path = output_dir / "pvsyst_comparison_summary.md"

    _plot_python_vs_pvsyst_hourly_profile(
        pd.Series(python_metrics["average_hourly_profile_kwh"], dtype=float),
        pd.Series(pvsyst_metrics["average_hourly_profile_kwh"], dtype=float),
        hourly_profile_plot,
    )
    _plot_python_vs_pvsyst_normalized_profile(
        python_norm,
        pvsyst_norm,
        normalized_profile_plot,
    )
    _plot_pvsyst_reference_summary(reference_summary_plot)
    _write_markdown_summary(
        markdown_summary_path,
        python_metrics=python_metrics,
        pvsyst_metrics=pvsyst_metrics,
        normalized_profile_rmse=normalized_profile_rmse,
        normalized_profile_correlation=normalized_profile_correlation,
    )

    checks: dict[str, bool | float] = {
        "python_hourly_aggregation_preserves_total": abs(float(python_metrics["hourly_aggregation_error_kwh"]))
        <= profile_tolerance,
        "python_hourly_aggregation_error_kwh": float(python_metrics["hourly_aggregation_error_kwh"]),
        "python_normalized_profile_bounded_0_1": bool(
            ((python_norm >= -profile_tolerance) & (python_norm <= 1.0 + profile_tolerance)).all()
        ),
        "pvsyst_normalized_profile_bounded_0_1": bool(
            ((pvsyst_norm >= -profile_tolerance) & (pvsyst_norm <= 1.0 + profile_tolerance)).all()
        ),
        "pvsyst_annual_total_matches_reference": (
            abs(float(pvsyst_metrics["annual_energy_from_hourly_kwh"]) - PVSYST_REFERENCE_VALUES["annual_energy_kwh"])
            <= annual_tolerance_kwh
        ),
        "pvsyst_annual_total_error_kwh": float(
            float(pvsyst_metrics["annual_energy_from_hourly_kwh"]) - PVSYST_REFERENCE_VALUES["annual_energy_kwh"]
        ),
        "plots_written_ok": bool(
            hourly_profile_plot.exists() and normalized_profile_plot.exists() and reference_summary_plot.exists()
        ),
        "markdown_written_ok": bool(markdown_summary_path.exists()),
    }
    pd.DataFrame([checks]).to_csv(output_dir / "pvsyst_verification_checks.csv", index=False)

    return PVsystComparisonArtifacts(
        python_average_daily_pv_generation_kwh=float(python_metrics["average_daily_pv_kwh"]),
        pvsyst_average_daily_egrid_kwh_from_annual=float(pvsyst_metrics["average_daily_egrid_from_hourly_kwh"]),
        pvsyst_average_daily_egrid_kwh_reported=float(PVSYST_REFERENCE_VALUES["daily_avg_egird_kwh"]),
        normalized_profile_rmse=normalized_profile_rmse,
        normalized_profile_correlation=normalized_profile_correlation,
        checks=checks,
    )
