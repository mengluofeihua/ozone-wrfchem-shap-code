import os
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLOTTING_DIR = ROOT / "code" / "plotting"


def run_script(name: str) -> None:
    runpy.run_path(str(PLOTTING_DIR / name), run_name="__main__")


def main() -> None:
    run_script("plot_surface_ozone_environment.py")
    run_script("plot_lidar_ozone_profiles.py")
    os.environ["SHAP_FEATURE_SET"] = "manuscript6"
    run_script("plot_shap_dependence.py")
    os.environ["SHAP_FEATURE_SET"] = "supplement6"
    run_script("plot_shap_dependence.py")
    print("Observational and SHAP figures generated.")


if __name__ == "__main__":
    main()
