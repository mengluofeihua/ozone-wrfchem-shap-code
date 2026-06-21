from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as colors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "recovered_tables" / "ozoneconcentration_combined.csv"
OUTPUT_DIR = ROOT / "outputs" / "figures"
ARTICLE_FIG_DIR = ROOT / "manuscript_materials" / "figures"

STUDY_START = pd.Timestamp("2023-09-01")
STUDY_END = pd.Timestamp("2024-08-31 23:59:59")
OBS_GAP_START = pd.Timestamp("2023-11-01")
OBS_GAP_END = pd.Timestamp("2024-03-31 23:59:59")
ALTITUDE_MIN_KM = 0.3
ALTITUDE_MAX_KM = 3.0

EPISODES = [
    ("E1", "2023-09-14", "2023-09-20"),
    ("E2", "2024-04-10", "2024-04-22"),
    ("E3", "2024-05-02", "2024-05-20"),
    ("E4", "2024-06-03", "2024-06-30"),
    ("E5", "2024-07-18", "2024-07-20"),
]

O3_LABEL = "O\u2083 concentration (\u03bcg/m\u00b3)"
DPI = 800

FONT_SIZES = {
    "title": 24,
    "axis_label": 22,
    "tick": 18,
    "event_tick": 16,
    "panel": 22,
    "annotation": 19,
    "colorbar_label": 22,
    "colorbar_tick": 18,
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.weight": "bold",
            "font.size": FONT_SIZES["tick"],
            "axes.labelsize": FONT_SIZES["axis_label"],
            "axes.titlesize": FONT_SIZES["title"],
            "xtick.labelsize": FONT_SIZES["tick"],
            "ytick.labelsize": FONT_SIZES["tick"],
            "axes.linewidth": 1.7,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "xtick.major.size": 6.5,
            "ytick.major.size": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_lidar_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, index_col=0)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.index = pd.to_datetime(df.index)

    altitude = pd.to_numeric(pd.Index(df.columns), errors="coerce")
    valid_cols = altitude.notna()
    df = df.loc[:, valid_cols]
    altitude = altitude[valid_cols].astype(float)

    altitude_mask = (altitude >= ALTITUDE_MIN_KM) & (altitude <= ALTITUDE_MAX_KM)
    df = df.loc[:, altitude_mask]
    altitude = altitude[altitude_mask]

    df.columns = altitude
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.sort_index()
    df = df.loc[(df.index >= STUDY_START) & (df.index <= STUDY_END)]
    df = df.loc[~((df.index >= OBS_GAP_START) & (df.index <= OBS_GAP_END))]
    return df


def profile_cmap() -> LinearSegmentedColormap:
    palette = [
        "#2c7bb6",
        "#00a6ca",
        "#00ccbc",
        "#90eb9d",
        "#ffff8c",
        "#f9d057",
        "#f29e2e",
        "#e76818",
        "#d7191c",
    ]
    cmap = LinearSegmentedColormap.from_list("o3_profile", palette)
    cmap.set_bad(color="#f3f3f3")
    return cmap


def mesh_profile(ax: plt.Axes, data: pd.DataFrame, x_values: np.ndarray, cmap, norm) -> None:
    if data.empty:
        raise ValueError("No lidar data are available for the requested time window.")

    altitude = data.columns.to_numpy(dtype=float)
    values = data.to_numpy(dtype=float)
    x_grid, y_grid = np.meshgrid(x_values, altitude, indexing="ij")
    ax.pcolormesh(x_grid, y_grid, values, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.set_ylim(ALTITUDE_MIN_KM, ALTITUDE_MAX_KM)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_yticks([0.3, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.tick_params(axis="both")
    for spine in ax.spines.values():
        spine.set_linewidth(1.7)


def set_annual_date_ticks(ax: plt.Axes, start: pd.Timestamp, end: pd.Timestamp, include_end: bool = False) -> None:
    ticks = list(pd.date_range(start.normalize().replace(day=1), end.normalize().replace(day=1), freq="MS"))
    if include_end and (not ticks or ticks[-1].to_period("M") != end.to_period("M")):
        ticks.append(end.normalize())
    ax.set_xlim(start, end)
    ax.set_xticks(mdates.date2num([tick.to_pydatetime() for tick in ticks]))
    labels = [tick.strftime("%Y-%m") for tick in ticks]
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=FONT_SIZES["tick"])


def set_event_date_ticks(ax: plt.Axes, start: pd.Timestamp, end: pd.Timestamp) -> None:
    span_days = max(1, int((end.normalize() - start.normalize()).days))
    display_start = start.normalize()
    display_end = end.normalize() + pd.Timedelta(days=1)
    ax.set_xlim(display_start, display_end)
    if span_days <= 2:
        tick_dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    else:
        middle = start.normalize() + pd.Timedelta(days=(span_days + 1) // 2)
        tick_dates = pd.DatetimeIndex([start.normalize(), middle, end.normalize()]).unique()
    tick_positions = list(tick_dates)
    tick_labels = [date.strftime("%m-%d") for date in tick_dates]
    ax.set_xticks(mdates.date2num([pos.to_pydatetime() for pos in tick_positions]))
    labels = ax.set_xticklabels(
        tick_labels,
        rotation=0,
        ha="center",
        fontsize=FONT_SIZES["event_tick"],
    )
    if labels:
        labels[0].set_ha("left")


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.02,
        0.88,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZES["panel"],
        fontweight="bold",
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2.5),
    )


def draw_main_profile(fig: plt.Figure, slot, annual: pd.DataFrame, cmap, norm) -> None:
    left = annual.loc[annual.index < OBS_GAP_START]
    right = annual.loc[annual.index > OBS_GAP_END]

    days_left = max(1, (left.index.max().normalize() - left.index.min().normalize()).days + 1)
    days_right = max(1, (right.index.max().normalize() - right.index.min().normalize()).days + 1)
    gs_main = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=slot, width_ratios=[days_left, days_right], wspace=0.045
    )
    ax_left = fig.add_subplot(gs_main[0])
    ax_right = fig.add_subplot(gs_main[1], sharey=ax_left)

    mesh_profile(ax_left, left, mdates.date2num(left.index.to_pydatetime()), cmap, norm)
    mesh_profile(ax_right, right, mdates.date2num(right.index.to_pydatetime()), cmap, norm)

    set_annual_date_ticks(ax_left, left.index.min(), left.index.max())
    set_annual_date_ticks(ax_right, right.index.min(), right.index.max(), include_end=True)
    ax_left.set_ylabel("Altitude (km)", fontweight="bold")
    ax_right.tick_params(labelleft=False)
    left_pos = ax_left.get_position()
    right_pos = ax_right.get_position()
    fig.text(
        (left_pos.x0 + right_pos.x1) / 2,
        max(left_pos.y1, right_pos.y1) + 0.012,
        "Annual lidar O\u2083 profile (observation gap: November-March)",
        ha="center",
        va="bottom",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )
    add_panel_label(ax_left, "(a)")

    ax_left.plot([1, 1], [-0.02, 1.02], transform=ax_left.transAxes, color="black", lw=2.3, ls="--")
    ax_right.plot([0, 0], [-0.02, 1.02], transform=ax_right.transAxes, color="black", lw=2.3, ls="--")


def draw_event_profile(
    ax: plt.Axes,
    data: pd.DataFrame,
    event_id: str,
    panel_label: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cmap,
    norm,
) -> None:
    x_values = mdates.date2num(data.index.to_pydatetime())
    mesh_profile(ax, data, x_values, cmap, norm)
    set_event_date_ticks(ax, start, end)
    ax.set_title(event_id, pad=8, fontweight="bold", fontsize=FONT_SIZES["title"])
    add_panel_label(ax, panel_label)


def build_figure(lidar: pd.DataFrame) -> plt.Figure:
    configure_style()
    cmap = profile_cmap()
    norm = colors.Normalize(vmin=0, vmax=240)

    fig = plt.figure(figsize=(21.5, 14.6))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.02, 1, 1], hspace=0.24)

    draw_main_profile(fig, gs[0], lidar, cmap, norm)

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], wspace=0.17)
    gs_bottom = gridspec.GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=gs[2],
        width_ratios=[1.65, 0.90],
        wspace=0.10,
    )

    event_axes: list[plt.Axes] = []
    for idx, (event_id, start, end) in enumerate(EPISODES[:3]):
        ax = fig.add_subplot(gs_top[idx])
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        event_data = lidar.loc[(lidar.index >= start_ts) & (lidar.index < end_ts + pd.Timedelta(days=1))]
        draw_event_profile(ax, event_data, event_id, f"({chr(98 + idx)})", start_ts, end_ts, cmap, norm)
        event_axes.append(ax)

    for idx, (event_id, start, end) in enumerate(EPISODES[3:]):
        ax = fig.add_subplot(gs_bottom[idx])
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        event_data = lidar.loc[(lidar.index >= start_ts) & (lidar.index < end_ts + pd.Timedelta(days=1))]
        draw_event_profile(ax, event_data, event_id, f"({chr(101 + idx)})", start_ts, end_ts, cmap, norm)
        event_axes.append(ax)

    for idx, ax in enumerate(event_axes):
        if idx in {0, 3}:
            ax.set_ylabel("Altitude (km)", fontweight="bold")
        else:
            ax.tick_params(labelleft=False)
        if idx >= 3:
            ax.set_xlabel("Date", fontweight="bold")

    cax = fig.add_axes([0.925, 0.12, 0.016, 0.74])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=cax, extend="max")
    cbar.set_label(O3_LABEL, fontweight="bold", fontsize=FONT_SIZES["colorbar_label"])
    cbar.ax.tick_params(labelsize=FONT_SIZES["colorbar_tick"], width=1.5)

    return fig


def save_outputs(fig: plt.Figure) -> list[Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTICLE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "Figure2_lidar_ozone_profiles"
    path = OUTPUT_DIR / f"{stem}.png"

    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    shutil.copy2(path, ARTICLE_FIG_DIR / path.name)

    return [path]


def main() -> None:
    lidar = load_lidar_data()
    fig = build_figure(lidar)
    paths = save_outputs(fig)
    plt.close(fig)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
