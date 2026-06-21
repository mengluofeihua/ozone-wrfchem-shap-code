# Code for Ozone Formation Mechanism Diagnostics

This repository contains the public code package for the manuscript:

**An integrated diagnostic framework for resolving heterogeneous ozone formation mechanisms using lidar observations, WRF-Chem diagnostics, and explainable machine learning**

## Companion data

The companion data package has been published on Zenodo:

https://doi.org/10.5281/zenodo.20717816

Download `Data_Package.zip` from Zenodo and extract it. To run the scripts in this repository, copy or merge the contents of `Zenodo_Data_Package/` into the repository root. After extraction, the repository root should contain `data/` and `outputs/`.

The deposited data include surface O3, meteorology, NO2, PM2.5, NOx and TVOCs, lidar observations, and SHAP analysis outputs used by the public code.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python code/release/validate_release_data.py
python code/release/generate_manuscript_figures.py
```

The workflow regenerates the observational surface figure, lidar figure, and SHAP dependence figures from the deposited data.

## Repository Contents

- `code/plotting/plot_surface_ozone_environment.py`: plots surface O3, meteorology, NOx, and TVOCs.
- `code/plotting/plot_lidar_ozone_profiles.py`: plots lidar-derived vertical O3 profiles.
- `code/plotting/plot_shap_dependence.py`: plots SHAP dependence relationships.
- `code/release/validate_release_data.py`: checks that required data files are present.
- `code/release/generate_manuscript_figures.py`: runs the public figure workflow.

## Citation

Please cite both the manuscript and the Zenodo data package when using these files. A separate Zenodo DOI can be generated for the GitHub code release after the repository is uploaded.
