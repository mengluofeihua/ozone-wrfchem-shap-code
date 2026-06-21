from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REQUIRED_FILES = [
    "data/observations/filled_nox_tvocs_simple_daily.csv",
    "data/processed/recovered_tables/O3_8h_24h_averages.csv",
    "data/processed/recovered_tables/daily_average_meteorology.csv",
    "data/processed/recovered_tables/ozoneconcentration_combined.csv",
    "outputs/shap_observation_constrained_groupcv/X_selected_all_hours.csv",
    "outputs/shap_observation_constrained_groupcv/shap_values_all_hours.csv",
    "outputs/shap_observation_constrained_groupcv/shap_feature_importance_all_hours.csv",
]


def main() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).exists()]
    if missing:
        raise SystemExit("Missing required files:\n" + "\n".join(missing))
    print(f"All {len(REQUIRED_FILES)} required files are present.")


if __name__ == "__main__":
    main()
