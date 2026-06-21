from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory
ROOT = Path(__file__).resolve().parents[2]
RECOVERED_DIR = ROOT / "data" / "processed" / "recovered_tables"
VOC_NOX_DIR = ROOT / "data" / "processed" / "voc&nox"
OUTPUT_DIR = ROOT / "outputs" / "figures"
ARTICLE_FIG_DIR = ROOT / "manuscript_materials" / "figures"

OZONE_FILE = RECOVERED_DIR / "O3_8h_24h_averages.csv"
FILLED_PRECURSOR_FILE = ROOT / "data" / "observations" / "filled_nox_tvocs_simple_daily.csv"
STUDY_START = pd.Timestamp("2023-09-01")
STUDY_END = pd.Timestamp("2024-08-31")
DISPLAY_END = STUDY_END + pd.Timedelta(days=1)
O3_THRESHOLD = 160.0
TVOC_MIN_SPECIES_FRACTION = 0.8
TVOC_SHORT_GAP_HOURS = 6
TVOC_MIN_DAILY_HOURS = 12
RANDOM_STATE = 42
MISSING_MARKERS = ["—", "--", "-", "", " ", "NA", "N/A", "nan", "NaN", "null", "Null"]

EPISODES = [
    {
        "id": "E1",
        "start": "2023-09-14",
        "end": "2023-09-20",
        "kind": "autumn_elevated",
        "core_high_o3_days": "reference period; no observed MDA8 O3 > 160",
        "selection_basis": "September relatively elevated O3 episode selected for observational comparison",
    },
    {
        "id": "E2",
        "start": "2024-04-10",
        "end": "2024-04-22",
        "kind": "pollution",
        "core_high_o3_days": "2024-04-21",
        "selection_basis": "April high-O3 episode including mid-April elevated O3 and the observed MDA8 O3 exceedance day",
    },
    {
        "id": "E3",
        "start": "2024-05-02",
        "end": "2024-05-20",
        "kind": "pollution",
        "core_high_o3_days": "2024-05-03 to 2024-05-04; 2024-05-17 to 2024-05-18",
        "selection_basis": "May high-O3 episode complex grouped from observed MDA8 O3 exceedance days",
    },
    {
        "id": "E4",
        "start": "2024-06-03",
        "end": "2024-06-30",
        "kind": "pollution",
        "core_high_o3_days": "2024-06-06; 2024-06-11; 2024-06-19; 2024-06-21; 2024-06-27 to 2024-06-29",
        "selection_basis": "June high-O3 episode complex grouped from observed MDA8 O3 exceedance days",
    },
    {
        "id": "E5",
        "start": "2024-07-18",
        "end": "2024-07-20",
        "kind": "pollution",
        "core_high_o3_days": "2024-07-19",
        "selection_basis": "July high-O3 episode with one-day buffers around observed MDA8 O3 exceedance",
    },
]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Sans"],
            "font.weight": "bold",
            "font.size": 15,
            "axes.labelsize": 17,
            "axes.titlesize": 17,
            "xtick.labelsize": 13,
            "ytick.labelsize": 14,
            "legend.fontsize": 13,
            "lines.linewidth": 2.2,
            "axes.linewidth": 1.35,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5.5,
            "ytick.major.size": 5.5,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def find_meteorology_file() -> Path:
    required = {"time", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "NOx"}
    for path in sorted(RECOVERED_DIR.glob("daily_average_*.csv")):
        try:
            columns = set(pd.read_csv(path, nrows=1).columns)
        except Exception:
            continue
        if required.issubset(columns):
            return path
    raise FileNotFoundError("Could not find the daily meteorology CSV with the required columns.")


def infer_time_column(frame: pd.DataFrame, path: Path) -> str:
    best_col = None
    best_count = 0
    for col in frame.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(frame[col], errors="coerce")
        in_range = parsed.between(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-31")).sum()
        if in_range > best_count:
            best_col = col
            best_count = int(in_range)
    if best_col is None or best_count < 10:
        raise ValueError(f"Could not infer time column in {path.name}")
    return str(best_col)


def load_tvoc_daily_for_figure() -> pd.DataFrame:
    daily = pd.read_csv(FILLED_PRECURSOR_FILE, parse_dates=["date"])
    daily = daily[
        (daily["date"] >= STUDY_START)
        & (daily["date"] <= STUDY_END)
    ].copy()
    daily["NOx_from_filled_file"] = pd.to_numeric(daily["NOx_filled"], errors="coerce")
    daily["TVOC"] = pd.to_numeric(daily["TVOCs_filled_ppbv"], errors="coerce")
    daily["TVOC_observed_shortgap"] = daily["TVOC"]
    daily["TVOC_model_filled"] = False
    daily["TVOC_fill_method"] = "provided in filled_nox_tvocs_simple_daily.csv"
    daily["TVOC_raw_daily_mean"] = pd.NA
    daily["TVOC_raw_observed_hours"] = pd.NA
    daily["TVOC_used_hours"] = pd.NA
    daily["TVOC_shortgap_filled_hours"] = pd.NA
    daily["TVOC_mean_species_fraction"] = pd.NA
    return daily

    # Legacy reader retained below for provenance; it is no longer used.
    hourly_frames = []
    for path in sorted(VOC_NOX_DIR.glob("*VOC*.xlsx")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            raw = pd.read_excel(path, dtype=object)
        raw.columns = [str(col).strip() for col in raw.columns]
        time_col = infer_time_column(raw, path)
        voc_cols = [col for col in raw.columns if "ppb" in str(col).lower() or "ppbv" in str(col).lower()]
        if not voc_cols:
            continue

        values = raw[voc_cols].replace(MISSING_MARKERS, pd.NA).apply(pd.to_numeric, errors="coerce")
        observed_species = values.notna().sum(axis=1)
        species_fraction = observed_species / len(voc_cols)
        tvoc = values.sum(axis=1, min_count=1).where(species_fraction >= TVOC_MIN_SPECIES_FRACTION)
        hourly_frames.append(
            pd.DataFrame(
                {
                    "time": pd.to_datetime(raw[time_col], errors="coerce").dt.floor("h"),
                    "TVOC_raw": tvoc,
                    "observed_species_fraction": species_fraction,
                    "source_file": path.name,
                }
            ).dropna(subset=["time"])
        )

    if not hourly_frames:
        raise FileNotFoundError(f"No usable VOC files found in {VOC_NOX_DIR}")

    hourly_raw = pd.concat(hourly_frames, ignore_index=True)
    hourly_raw = hourly_raw[
        (hourly_raw["time"] >= STUDY_START) & (hourly_raw["time"] <= STUDY_END + pd.Timedelta(hours=23))
    ].copy()
    hourly = (
        hourly_raw.groupby("time", as_index=False)
        .agg(
            TVOC_raw=("TVOC_raw", "mean"),
            observed_species_fraction=("observed_species_fraction", "mean"),
            n_source_rows=("TVOC_raw", "count"),
        )
        .sort_values("time")
    )

    full_hours = pd.DataFrame({"time": pd.date_range(STUDY_START, STUDY_END + pd.Timedelta(hours=23), freq="h")})
    hourly = full_hours.merge(hourly, on="time", how="left")
    hourly["TVOC_shortgap"] = hourly.set_index("time")["TVOC_raw"].interpolate(
        method="time",
        limit=TVOC_SHORT_GAP_HOURS,
        limit_direction="both",
        limit_area="inside",
    ).to_numpy()
    hourly["TVOC_was_shortgap_filled"] = hourly["TVOC_raw"].isna() & hourly["TVOC_shortgap"].notna()
    hourly["date"] = hourly["time"].dt.floor("D")

    daily = (
        hourly.groupby("date", as_index=False)
        .agg(
            TVOC=("TVOC_shortgap", "mean"),
            TVOC_raw_daily_mean=("TVOC_raw", "mean"),
            TVOC_raw_observed_hours=("TVOC_raw", "count"),
            TVOC_used_hours=("TVOC_shortgap", "count"),
            TVOC_shortgap_filled_hours=("TVOC_was_shortgap_filled", "sum"),
            TVOC_mean_species_fraction=("observed_species_fraction", "mean"),
        )
        .sort_values("date")
    )
    daily.loc[daily["TVOC_used_hours"] < TVOC_MIN_DAILY_HOURS, "TVOC"] = pd.NA
    daily["TVOC_observed_shortgap"] = daily["TVOC"]
    return daily


def fill_daily_nox(meteorology: pd.DataFrame) -> pd.DataFrame:
    meteorology = meteorology.sort_values("time").copy()
    meteorology["NOx_raw"] = pd.to_numeric(meteorology["NOx"], errors="coerce")
    meteorology["NOx_was_filled"] = meteorology["NOx_raw"].isna()
    filled = (
        meteorology.set_index("time")["NOx_raw"]
        .interpolate(method="time", limit_direction="both")
        .ffill()
        .bfill()
    )
    meteorology["NOx"] = filled.reindex(meteorology["time"]).to_numpy()
    meteorology["NOx_fill_method"] = meteorology["NOx_was_filled"].map(
        {True: "time interpolation", False: "observed"}
    )
    return meteorology


def fill_daily_tvoc(meteorology: pd.DataFrame, ozone: pd.DataFrame) -> pd.DataFrame:
    frame = meteorology.merge(ozone[["date", "average_O3_8h_24h"]], on="date", how="left").copy()
    day_of_year = frame["date"].dt.dayofyear.astype(float)
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 366.0)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 366.0)

    feature_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m_ms",
        "NOx",
        "average_O3_8h_24h",
        "doy_sin",
        "doy_cos",
    ]
    X = frame[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.interpolate(method="linear", limit_direction="both").ffill().bfill()

    observed = frame["TVOC_observed_shortgap"].notna()
    if observed.sum() < 30:
        fallback = frame.set_index("date")["TVOC_observed_shortgap"].interpolate(
            method="time",
            limit_direction="both",
        )
        frame["TVOC"] = fallback.reindex(frame["date"]).to_numpy()
        fill_label = "time interpolation"
    else:
        model = RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        model.fit(X.loc[observed], frame.loc[observed, "TVOC_observed_shortgap"])
        predicted = model.predict(X)
        frame["TVOC"] = frame["TVOC_observed_shortgap"].where(observed, predicted)
        fill_label = "random-forest imputation"

    frame["TVOC_model_filled"] = ~observed
    frame["TVOC_fill_method"] = observed.map(
        {True: "observed/short-gap interpolation", False: fill_label}
    )
    return frame.drop(columns=["average_O3_8h_24h", "doy_sin", "doy_cos"])


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    ozone = pd.read_csv(OZONE_FILE)
    ozone["date"] = pd.to_datetime(ozone["date"], format="%Y%m%d", errors="coerce")
    ozone = ozone.dropna(subset=["date"])
    ozone = ozone[(ozone["date"] >= STUDY_START) & (ozone["date"] <= STUDY_END)].copy()

    met_file = find_meteorology_file()
    meteorology = pd.read_csv(met_file)
    meteorology["time"] = pd.to_datetime(meteorology["time"], errors="coerce")
    meteorology = meteorology.dropna(subset=["time"])
    meteorology = meteorology[(meteorology["time"] >= STUDY_START) & (meteorology["time"] <= STUDY_END)].copy()
    meteorology["date"] = meteorology["time"].dt.floor("D")
    meteorology["wind_speed_10m_ms"] = meteorology["wind_speed_10m"] * 0.27778
    meteorology = fill_daily_nox(meteorology)

    tvoc = load_tvoc_daily_for_figure()
    meteorology = meteorology.merge(tvoc, on="date", how="left")
    meteorology["NOx"] = meteorology["NOx_from_filled_file"].combine_first(meteorology["NOx"])
    meteorology = meteorology.drop(columns=["NOx_from_filled_file"])
    if meteorology["NOx"].isna().any():
        raise ValueError("Missing NOx values remain after filling.")
    if meteorology["TVOC"].isna().any():
        raise ValueError("Missing TVOCs values remain after loading filled precursor data.")

    return ozone, meteorology


def shade_episodes(ax: plt.Axes, label: bool = False) -> None:
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    for idx, item in enumerate(EPISODES):
        start = pd.Timestamp(item["start"])
        end = pd.Timestamp(item["end"])
        end_display = end + pd.Timedelta(days=1)
        is_autumn_elevated = item.get("kind") == "autumn_elevated"
        color = "#8d99ae" if is_autumn_elevated else "#ef6f6c"
        text_color = "#4f5662" if is_autumn_elevated else "#8f1d1d"
        ax.axvspan(start, end_display, color=color, alpha=0.18 if is_autumn_elevated else 0.22, linewidth=0)
        if label:
            midpoint = start + (end_display - start) / 2
            ax.text(
                midpoint,
                0.92 if idx % 2 == 0 else 0.84,
                item["id"],
                transform=transform,
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color=text_color,
            )


def mark_exceedance_days(ax: plt.Axes, ozone: pd.DataFrame) -> None:
    return
    exceed = ozone.loc[ozone["average_O3_8h_24h"] > O3_THRESHOLD].copy()
    if exceed.empty:
        return
    ax.scatter(
        exceed["date"],
        exceed["average_O3_8h_24h"],
        s=42,
        marker="o",
        color="#b5171e",
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
        label="MDA8 O$_3$ > 160",
    )


def format_axes(axes: list[plt.Axes] | tuple[plt.Axes, ...]) -> None:
    for ax in axes:
        ax.set_xlim(STUDY_START, DISPLAY_END)
        ax.grid(True, linestyle="--", color="#b6b6b6", alpha=0.45, linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_linewidth(1.35)

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].set_xlabel("Date", fontweight="bold")
    plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")


def plot_tvoc_filled(
    ax: plt.Axes,
    frame: pd.DataFrame,
    color: str = "#7f5539",
) -> tuple[list, list]:
    tvoc_line = ax.plot(
        frame["time"],
        frame["TVOC"],
        color=color,
        linewidth=2.4,
        label="TVOCs",
    )
    return tvoc_line, ["TVOCs"]


def save_figure(fig: plt.Figure, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base_path.with_suffix(".png"), dpi=600, bbox_inches="tight")


def copy_for_article(base_path: Path) -> None:
    ARTICLE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    src = base_path.with_suffix(".png")
    if src.exists():
        shutil.copy2(src, ARTICLE_FIG_DIR / src.name)


def plot_main_figure(ozone: pd.DataFrame, meteorology: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16.2, 13.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1.12, 1.0, 1.0, 1.0], "hspace": 0.24},
    )

    axes[0].plot(
        ozone["date"],
        ozone["average_O3_8h_24h"],
        color="#1f77b4",
        label="City-mean MDA8 O$_3$",
    )
    axes[0].axhline(
        O3_THRESHOLD,
        color="#b5171e",
        linestyle="--",
        linewidth=2.0,
        label="160 $\\mu$g/m$^3$",
    )
    mark_exceedance_days(axes[0], ozone)
    axes[0].set_ylabel("O$_3$ ($\\mu$g/m$^3$)", color="#1f77b4", fontweight="bold")
    axes[0].tick_params(axis="y", colors="#1f77b4")
    axes[0].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        ncol=2,
        borderaxespad=0,
    )
    axes[0].text(0.012, 0.84, "(a)", transform=axes[0].transAxes, fontsize=17, fontweight="bold")
    shade_episodes(axes[0], label=True)

    axes[1].plot(
        meteorology["time"],
        meteorology["temperature_2m"],
        color="#d95f02",
        label="Temperature",
    )
    axes[1].set_ylabel("Temperature ($^\\circ$C)", color="#d95f02", fontweight="bold")
    axes[1].tick_params(axis="y", colors="#d95f02")
    ax_rh = axes[1].twinx()
    ax_rh.plot(
        meteorology["time"],
        meteorology["relative_humidity_2m"],
        color="#2a9d8f",
        label="RH",
    )
    ax_rh.set_ylabel("RH (%)", color="#2a9d8f", fontweight="bold")
    ax_rh.tick_params(axis="y", colors="#2a9d8f")
    lines, labels = axes[1].get_legend_handles_labels()
    lines_rh, labels_rh = ax_rh.get_legend_handles_labels()
    axes[1].legend(
        lines + lines_rh,
        labels + labels_rh,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        ncol=3,
        borderaxespad=0,
    )
    axes[1].text(0.012, 0.84, "(b)", transform=axes[1].transAxes, fontsize=17, fontweight="bold")
    shade_episodes(axes[1], label=False)

    axes[2].plot(
        meteorology["time"],
        meteorology["wind_speed_10m_ms"],
        color="#6a4c93",
        label="Wind speed",
    )
    axes[2].set_ylabel("Wind speed (m/s)", color="#6a4c93", fontweight="bold")
    axes[2].tick_params(axis="y", colors="#6a4c93")
    axes[2].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        borderaxespad=0,
    )
    axes[2].text(0.012, 0.84, "(c)", transform=axes[2].transAxes, fontsize=17, fontweight="bold")
    shade_episodes(axes[2], label=False)

    axes[3].plot(
        meteorology["time"],
        meteorology["NOx"],
        color="#c1121f",
        label="NO$_x$",
    )
    axes[3].set_ylabel("NO$_x$ ($\\mu$g/m$^3$)", color="#c1121f", fontweight="bold")
    axes[3].tick_params(axis="y", colors="#c1121f")
    ax_tvoc = axes[3].twinx()
    tvoc_lines, tvoc_labels = plot_tvoc_filled(ax_tvoc, meteorology)
    ax_tvoc.set_ylabel("TVOCs (ppbv)", color="#7f5539", fontweight="bold")
    ax_tvoc.tick_params(axis="y", colors="#7f5539")
    lines, labels = axes[3].get_legend_handles_labels()
    axes[3].legend(
        lines + tvoc_lines,
        labels + tvoc_labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        ncol=2,
        borderaxespad=0,
    )
    axes[3].text(0.012, 0.84, "(d)", transform=axes[3].transAxes, fontsize=17, fontweight="bold")
    shade_episodes(axes[3], label=False)

    for twin_ax in [ax_rh, ax_tvoc]:
        twin_ax.set_xlim(STUDY_START, DISPLAY_END)
        for spine in twin_ax.spines.values():
            spine.set_linewidth(1.35)

    format_axes(list(axes))
    fig.align_ylabels(axes)

    out_base = OUTPUT_DIR / "Figure1_revised_meteorology_precursors_overview"
    save_figure(fig, out_base)
    copy_for_article(out_base)
    plt.close(fig)
    return out_base


def plot_episode_overview_figure(ozone: pd.DataFrame, meteorology: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16.2, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.04, 1.0], "hspace": 0.22},
    )

    axes[0].plot(
        ozone["date"],
        ozone["average_O3_8h_24h"],
        color="#1f77b4",
        label="City-mean MDA8 O$_3$",
    )
    axes[0].axhline(
        O3_THRESHOLD,
        color="#b5171e",
        linestyle="--",
        linewidth=2.0,
        label="160 $\\mu$g/m$^3$",
    )
    mark_exceedance_days(axes[0], ozone)
    axes[0].set_ylabel("O$_3$ ($\\mu$g/m$^3$)", color="#1f77b4", fontweight="bold")
    axes[0].tick_params(axis="y", colors="#1f77b4")
    axes[0].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        ncol=2,
        borderaxespad=0,
    )
    axes[0].text(0.012, 0.80, "(a)", transform=axes[0].transAxes, fontsize=17, fontweight="bold")
    shade_episodes(axes[0], label=True)

    axes[1].plot(
        meteorology["time"],
        meteorology["temperature_2m"],
        color="#d95f02",
        label="Temperature",
    )
    axes[1].set_ylabel("Temperature ($^\\circ$C)", color="#d95f02", fontweight="bold")
    axes[1].tick_params(axis="y", colors="#d95f02")
    axes[1].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        borderaxespad=0,
    )
    axes[1].text(0.012, 0.80, "(b)", transform=axes[1].transAxes, fontsize=17, fontweight="bold")
    shade_episodes(axes[1], label=False)

    format_axes(list(axes))
    fig.align_ylabels(axes)

    out_base = OUTPUT_DIR / "Figure1_revised_episode_overview"
    save_figure(fig, out_base)
    copy_for_article(out_base)
    plt.close(fig)
    return out_base


def plot_supplement_figure(meteorology: pd.DataFrame) -> Path:
    panels = [
        ("relative_humidity_2m", "Relative humidity (%)", "#2a9d8f"),
        ("wind_speed_10m_ms", "Wind speed (m/s)", "#6a4c93"),
        ("wind_direction_10m", "Wind direction ($^\\circ$)", "#457b9d"),
        ("NOx", "NO$_x$ ($\\mu$g/m$^3$)", "#c1121f"),
        ("TVOC", "TVOCs (ppbv)", "#7f5539"),
    ]

    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(15.5, 13.2),
        sharex=True,
        gridspec_kw={"hspace": 0.24},
    )

    for idx, (column, label, color) in enumerate(panels):
        ax = axes[idx]
        if column == "TVOC":
            plot_tvoc_filled(ax, meteorology, color=color)
        else:
            ax.plot(meteorology["time"], meteorology[column], color=color, label=label)
        ax.set_ylabel(label, color=color, fontweight="bold")
        ax.tick_params(axis="y", colors=color)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.02),
            frameon=False,
            borderaxespad=0,
        )
        ax.text(0.012, 0.78, f"({chr(97 + idx)})", transform=ax.transAxes, fontsize=17, fontweight="bold")
        shade_episodes(ax, label=(idx == 0))
        if column == "wind_direction_10m":
            ax.set_yticks([0, 90, 180, 270, 360])
            ax.set_ylim(-12, 372)

    format_axes(list(axes))
    fig.align_ylabels(axes)

    out_base = OUTPUT_DIR / "FigureS_supporting_meteorology_precursors"
    save_figure(fig, out_base)
    copy_for_article(out_base)
    plt.close(fig)
    return out_base


def save_episode_table() -> Path:
    table = pd.DataFrame(EPISODES)
    table["start"] = pd.to_datetime(table["start"]).dt.strftime("%Y-%m-%d")
    table["end"] = pd.to_datetime(table["end"]).dt.strftime("%Y-%m-%d")
    table["role"] = table["kind"].map(
        {
            "autumn_elevated": "September relatively elevated O3 analysis window shown in revised Figure 1",
            "pollution": "pollution analysis window covering observed MDA8 O3 > 160",
        }
    )
    out_path = OUTPUT_DIR / "Figure1_revised_episode_windows.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    return out_path


def save_precursor_fill_diagnostics(meteorology: pd.DataFrame) -> Path:
    diagnostics = meteorology[
        [
            "date",
            "NOx",
            "TVOC",
        ]
    ].copy()
    diagnostics.insert(1, "location", "Changchun")
    diagnostics = diagnostics.rename(columns={"TVOC": "TVOCs_filled_ppbv", "NOx": "NOx_filled"})
    out_path = OUTPUT_DIR / "Figure1_precursor_fill_diagnostics.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def main() -> None:
    configure_style()
    ozone, meteorology = load_inputs()
    main_base = plot_main_figure(ozone, meteorology)
    supp_base = plot_supplement_figure(meteorology)
    episode_table = save_episode_table()
    fill_diagnostics = save_precursor_fill_diagnostics(meteorology)

    print("Saved revised main Figure 1:")
    print(main_base.with_suffix(".png"))
    print("Saved supplementary supporting figure:")
    print(supp_base.with_suffix(".png"))
    print("Saved episode window table:")
    print(episode_table)
    print("Saved precursor fill diagnostics:")
    print(fill_diagnostics)


if __name__ == "__main__":
    main()
