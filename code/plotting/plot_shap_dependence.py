from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde
from statsmodels.nonparametric.smoothers_lowess import lowess


PROJECT_DIR = Path(__file__).resolve().parents[2]
SHAP_DIR = Path(
    os.environ.get(
        "SHAP_DIR",
        PROJECT_DIR / "outputs" / "shap_observation_constrained_groupcv",
    )
)
OUTPUT_DIR = Path(os.environ.get("SHAP_DEPENDENCE_OUTPUT_DIR", SHAP_DIR / "dependence_marginal_fit"))
FEATURE_SET = os.environ.get("SHAP_FEATURE_SET", "manuscript6")
SAMPLE_SCOPE = "all_hours"

matplotlib.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


FEATURES = []
SUPPLEMENT_FEATURES = []
MONOTONIC_INCREASING_FEATURES = {"T2", "TVOC_x_T2_c"}
MAIN_BASENAME = "shap_dependence_marginal_fit"
SUPPLEMENT_BASENAME = "shap_dependence_supplement_marginal_fit"
MAIN_FIGSIZE = (14.4, 8.9)
SUPPLEMENT_FIGSIZE = (14.4, 8.9)


FEATURE_LABELS = {
    "T2": "T$_2$",
    "RH2": "RH$_2$",
    "WS": "WS",
    "WD_sin": "WD sin",
    "WD_cos": "WD cos",
    "hour_sin": "Hour sin",
    "hour_cos": "Hour cos",
    "NO2": "NO$_2$",
    "PM2.5": "PM$_{2.5}$",
    "TVOC_ppb": "TVOCs",
    "TVOC_x_NO2_c": "TVOCs x NO$_2$",
    "TVOC_x_T2_c": "TVOCs x T$_2$",
}

FEATURE_AXIS_LABELS = {
    "T2": "T$_2$ ($^\\circ$C)",
    "RH2": "RH$_2$ (%)",
    "WS": "WS (m/s)",
    "WD_sin": "WD sin",
    "WD_cos": "WD cos",
    "hour_sin": "Hour sin",
    "hour_cos": "Hour cos",
    "NO2": "NO$_2$ ($\\mu$g/m$^3$)",
    "PM2.5": "PM$_{2.5}$ ($\\mu$g/m$^3$)",
    "TVOC_ppb": "TVOCs (ppbv)",
    "TVOC_x_NO2_c": "Centered TVOCs x NO$_2$ (ppbv $\\cdot$ $\\mu$g/m$^3$)",
    "TVOC_x_T2_c": "Centered TVOCs x T$_2$ (ppbv $\\cdot$ $^\\circ$C)",
}


def display_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def ranked_available_features() -> list[str]:
    importance_name = "shap_feature_importance_all_hours.csv"
    feature_name = "X_selected_all_hours.csv"
    importance = pd.read_csv(SHAP_DIR / importance_name)
    X_columns = pd.read_csv(SHAP_DIR / feature_name, nrows=0, index_col=0).columns
    available = set(X_columns)
    return [feature for feature in importance["feature"].tolist() if feature in available]


if FEATURE_SET == "auto_top":
    ranked = ranked_available_features()
    FEATURES = [(feature, display_label(feature)) for feature in ranked[:6]]
    SUPPLEMENT_FEATURES = [(feature, display_label(feature)) for feature in ranked[6:16]]
    MAIN_BASENAME = "shap_dependence_main6_auto_top_marginal_fit"
    SUPPLEMENT_BASENAME = "shap_dependence_supplement10_auto_top_marginal_fit"
    MAIN_FIGSIZE = (14.4, 8.9)
    SUPPLEMENT_FIGSIZE = (14.4, 12.0)

if FEATURE_SET == "all_selected":
    ranked = ranked_available_features()
    FEATURES = [(feature, display_label(feature)) for feature in ranked]
    SUPPLEMENT_FEATURES = []
    MAIN_BASENAME = "shap_dependence_all_selected_marginal_fit"
    MAIN_FIGSIZE = (14.4, 16.0)

if FEATURE_SET == "manuscript6":
    FEATURES = [
        ("T2", "T$_2$"),
        ("NO2", "NO$_2$"),
        ("RH2", "RH$_2$"),
        ("PM2.5", "PM$_{2.5}$"),
        ("TVOC_ppb", "TVOCs"),
        ("WS", "WS"),
    ]
    SUPPLEMENT_FEATURES = []
    MAIN_BASENAME = "shap_dependence_manuscript6_marginal_fit"
    MAIN_FIGSIZE = (15.2, 9.4)

if FEATURE_SET == "supplement6":
    FEATURES = [
        ("WD_sin", "WD sin"),
        ("WD_cos", "WD cos"),
        ("hour_sin", "Hour sin"),
        ("hour_cos", "Hour cos"),
        ("TVOC_x_NO2_c", "TVOCs x NO$_2$"),
        ("TVOC_x_T2_c", "TVOCs x T$_2$"),
    ]
    SUPPLEMENT_FEATURES = []
    MAIN_BASENAME = "shap_dependence_supplement6_marginal_fit"
    MAIN_FIGSIZE = (15.2, 9.4)


def binned_median(
    x: np.ndarray,
    y: np.ndarray,
    n_bins: int = 28,
    min_count: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 20 or np.unique(x).size < 6:
        return np.array([]), np.array([]), np.array([])

    lower, upper = np.quantile(x, [0.005, 0.995])
    central = (x >= lower) & (x <= upper)
    x = x[central]
    y = y[central]

    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 4:
        return np.array([]), np.array([]), np.array([])

    xs = []
    ys = []
    counts = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            mask = (x >= left) & (x <= right)
        else:
            mask = (x >= left) & (x < right)
        if mask.sum() >= min_count:
            xs.append(np.median(x[mask]))
            ys.append(np.median(y[mask]))
            counts.append(mask.sum())

    return np.array(xs), np.array(ys), np.array(counts)


def density_weighted_binned_median(
    x: np.ndarray,
    y: np.ndarray,
    n_bins: int = 34,
    min_count: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 30 or np.unique(x).size < 6:
        return np.array([]), np.array([]), np.array([])

    lower, upper = np.quantile(x, [0.015, 0.985])
    central = (x >= lower) & (x <= upper)
    x = x[central]
    y = y[central]
    if len(x) < 30:
        return np.array([]), np.array([]), np.array([])

    density_weights = point_density_weights(x, y)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 4:
        return np.array([]), np.array([]), np.array([])

    xs = []
    ys = []
    counts = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            mask = (x >= left) & (x <= right)
        else:
            mask = (x >= left) & (x < right)
        if mask.sum() >= min_count:
            weights = density_weights[mask]
            xs.append(weighted_quantile(x[mask], weights, 0.5))
            ys.append(weighted_quantile(y[mask], weights, 0.5))
            counts.append(mask.sum())

    xs = np.array(xs)
    ys = np.array(ys)
    counts = np.array(counts)
    good = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(counts)
    return xs[good], ys[good], counts[good]


def fitted_curve(x: np.ndarray, y: np.ndarray, n_grid: int = 260) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 30 or np.unique(x).size < 4:
        return np.array([]), np.array([])

    lower, upper = np.quantile(x, [0.01, 0.99])
    central = (x >= lower) & (x <= upper)
    x = x[central]
    y = y[central]
    if len(x) < 30 or np.unique(x).size < 4:
        return np.array([]), np.array([])

    frac = 0.38 if len(x) >= 600 else 0.48
    frac = max(0.22, min(frac, 0.55))

    try:
        fitted = lowess(y, x, frac=frac, it=2, return_sorted=True)
        sx = fitted[:, 0]
        sy = fitted[:, 1]
    except (ValueError, np.linalg.LinAlgError):
        bx, by, _ = binned_median(x, y)
        if len(bx) < 4:
            return np.array([]), np.array([])
        sx, sy = bx, by

    unique_x, inverse = np.unique(sx, return_inverse=True)
    if len(unique_x) != len(sx):
        sy = np.array([np.median(sy[inverse == idx]) for idx in range(len(unique_x))])
        sx = unique_x

    grid = np.linspace(sx.min(), sx.max(), n_grid)
    smooth = np.interp(grid, sx, sy)
    sigma = 4.2 if len(sx) > 20 else 2.8
    smooth = gaussian_filter1d(smooth, sigma=sigma, mode="nearest")
    return grid, smooth


def point_density_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(x) < 30 or np.unique(x).size < 4 or np.unique(y).size < 4:
        return np.ones_like(x, dtype=float)

    try:
        density = gaussian_kde(np.vstack([x, y]))(np.vstack([x, y]))
    except (np.linalg.LinAlgError, ValueError):
        return np.ones_like(x, dtype=float)

    density = np.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
    if np.nanmax(density) <= 0:
        return np.ones_like(x, dtype=float)

    floor = np.quantile(density, 0.08)
    density = np.where(density < floor, floor, density)
    weights = np.sqrt(density / np.nanmedian(density))
    return np.clip(weights, 0.25, 4.0)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    total = sorted_weights.sum()
    if total <= 0:
        return float("nan")
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    return float(np.interp(quantile * total, cumulative, sorted_values))


def sigmoid_curve(x: np.ndarray, baseline: float, amplitude: float, midpoint: float, scale: float) -> np.ndarray:
    z = np.clip((x - midpoint) / scale, -60, 60)
    return baseline + amplitude / (1 + np.exp(-z))


def monotonic_fitted_curve(x: np.ndarray, y: np.ndarray, n_grid: int = 260) -> tuple[np.ndarray, np.ndarray]:
    bx, by, counts = binned_median(x, y)
    if len(bx) < 4:
        return np.array([]), np.array([])

    x_range = bx.max() - bx.min()
    y_range = by.max() - by.min()
    if x_range <= 0 or y_range <= 0:
        return np.array([]), np.array([])

    p0 = [by.min(), y_range, np.median(bx), max(x_range / 8, 1e-6)]
    bounds = (
        [by.min() - 2 * y_range, 0, bx.min(), max(x_range / 200, 1e-6)],
        [by.max() + 2 * y_range, 4 * y_range, bx.max(), x_range * 5],
    )
    sigma = 1 / np.sqrt(counts)

    try:
        params, _ = curve_fit(
            sigmoid_curve,
            bx,
            by,
            p0=p0,
            bounds=bounds,
            sigma=sigma,
            maxfev=30000,
        )
        grid = np.linspace(bx.min(), bx.max(), n_grid)
        return grid, sigmoid_curve(grid, *params)
    except (RuntimeError, ValueError):
        return fitted_curve(x, y, n_grid=n_grid)


def density_on_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.zeros_like(grid)

    if np.unique(values).size < 3:
        hist, edges = np.histogram(values, bins=min(8, max(3, np.unique(values).size + 1)), density=True)
        centers = (edges[:-1] + edges[1:]) / 2
        return np.interp(grid, centers, hist, left=0, right=0)

    try:
        density = gaussian_kde(values)(grid)
    except (np.linalg.LinAlgError, ValueError):
        hist, edges = np.histogram(values, bins=24, density=True)
        centers = (edges[:-1] + edges[1:]) / 2
        density = np.interp(grid, centers, hist, left=0, right=0)

    return np.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)


def plot_marginal_axes(ax_top, ax_right, x, y):
    xlim = ax_top.get_xlim()
    ylim = ax_right.get_ylim()
    x_grid = np.linspace(xlim[0], xlim[1], 300)
    y_grid = np.linspace(ylim[0], ylim[1], 300)
    x_density = density_on_grid(x, x_grid)
    y_density = density_on_grid(y, y_grid)

    ax_top.fill_between(x_grid, 0, x_density, color="#2A7FB8", alpha=0.25, lw=0)
    ax_top.plot(x_grid, x_density, color="#2A7FB8", lw=1.0, alpha=0.9)
    ax_right.fill_betweenx(y_grid, 0, y_density, color="#2A7FB8", alpha=0.25, lw=0)
    ax_right.plot(y_density, y_grid, color="#2A7FB8", lw=1.0, alpha=0.9)

    ax_top.set_ylim(bottom=0)
    ax_right.set_xlim(left=0)
    ax_top.axis("off")
    ax_right.axis("off")


def plot_panel(ax, ax_top, ax_right, x, y, feature, label, panel_label):
    ax.scatter(
        x,
        y,
        color="#2A7FB8",
        s=17,
        alpha=0.56,
        edgecolors="none",
    )
    sx, sy = fitted_curve(x, y)
    if len(sx) > 0:
        ax.plot(
            sx,
            sy,
            color="#1f77b4",
            lw=2.15,
            alpha=0.98,
            solid_capstyle="round",
            solid_joinstyle="round",
            antialiased=True,
        )

    ax.axhline(0, color="0.55", lw=1.1, ls="--")
    ax.set_title(f"({panel_label}) {label}", loc="left", fontsize=14, fontweight="bold")
    ax.set_xlabel(FEATURE_AXIS_LABELS.get(feature, label), fontsize=12)
    ax.set_ylabel("SHAP value", fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, ls=":", lw=0.6, color="0.82")
    plot_marginal_axes(ax_top, ax_right, x, y)


def load_data():
    feature_name = "X_selected_all_hours.csv"
    shap_name = "shap_values_all_hours.csv"
    X = pd.read_csv(SHAP_DIR / feature_name, index_col=0, parse_dates=True)
    shap_values = pd.read_csv(SHAP_DIR / shap_name, index_col=0, parse_dates=True)
    X = X.sort_index().reset_index(drop=True)
    shap_values = shap_values.sort_index().reset_index(drop=True)
    return X, shap_values


def make_figure(features, basename, figsize):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUTPUT_DIR / f"{basename}.png"

    with png.open("w+b") as png_handle:
        X, shap_values = load_data()

        n = len(features)
        ncols = 2 if n == 4 else (3 if n > 3 else n)
        nrows = int(np.ceil(n / ncols))
        fig = plt.figure(figsize=figsize, dpi=300, constrained_layout=True)
        outer = fig.add_gridspec(nrows, ncols, wspace=0.30, hspace=0.42)

        try:
            panel_letters = "abcdefghijklmnopqrstuvwxyz"
            for i, (feature, label) in enumerate(features):
                row = i // ncols
                col = i % ncols
                inner = outer[row, col].subgridspec(
                    2,
                    2,
                    height_ratios=[0.22, 1.0],
                    width_ratios=[1.0, 0.22],
                    hspace=0.03,
                    wspace=0.03,
                )
                ax = fig.add_subplot(inner[1, 0])
                ax_top = fig.add_subplot(inner[0, 0], sharex=ax)
                ax_right = fig.add_subplot(inner[1, 1], sharey=ax)
                ax_blank = fig.add_subplot(inner[0, 1])
                ax_blank.axis("off")

                x = X[feature].to_numpy()
                y = shap_values[feature].to_numpy()
                plot_panel(ax, ax_top, ax_right, x, y, feature, label, panel_letters[i])

            fig.savefig(png_handle, format="png", dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
    return [png]


def main():
    outputs = []
    if FEATURES:
        outputs.extend(make_figure(FEATURES, MAIN_BASENAME, figsize=MAIN_FIGSIZE))
    if SUPPLEMENT_FEATURES:
        outputs.extend(make_figure(SUPPLEMENT_FEATURES, SUPPLEMENT_BASENAME, figsize=SUPPLEMENT_FIGSIZE))

    print("Saved SHAP dependence figures:")
    for path in outputs:
        print(path.resolve())


if __name__ == "__main__":
    main()
