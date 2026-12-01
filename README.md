# Data and code for "XGBoost-Based Prediction Model for Tubing Leakage Flow Rate in HPHT Gas Wells"

This repository contains the CFD dataset, the augmented training set, the model-evaluation
outputs and the Python code associated with the manuscript submitted to
*Energy Sources, Part A: Recovery, Utilization, and Environmental Effects*.

The study combines three-dimensional CFD simulation of irregular tubing leak holes with an
XGBoost-based correction of the discharge coefficient, and provides an explicit leakage flow
rate prediction model for HPHT gas wells.

## Repository structure

```
.
├── data/
│   ├── 01_raw_cfd/           216 raw CFD samples (4 parametric sweeps)
│   ├── 02_augmented/         augmented training set (1296 samples)
│   ├── 03_model_training/    split, metrics, predictions, hyperparameters
│   ├── 04_flow_profiles/     axis / centerline / wall profiles behind Figures 5-15
│   └── 05_validation/        theoretical validation and grid-independence data
├── code/                     Python scripts (see "Code" below)
└── README.md
```

## Data description

### 01_raw_cfd — raw CFD samples (216 cases in total)

All flow rates are leakage mass flow rates in kg/s. Each CSV has a unit row in line 2.

| File | Cases | Description |
| --- | --- | --- |
| `diameter_60.csv` | 60 | Leak-hole diameter sweep. Columns: tubing pressure, annulus pressure, leak-hole diameter, mass flow rate |
| `crack_width_60.csv` | 60 | Crack (slit) sweep. Columns: tubing pressure, annulus pressure, crack width, equivalent diameter, mass flow rate |
| `ellipticity_48.csv` | 48 | Ellipticity sweep. Columns: tubing pressure, annulus pressure, ellipticity ratio, mass flow rate |
| `inclination_angle_48.csv` | 48 | Leak-hole inclination angle sweep. Columns: tubing pressure, annulus pressure, angle, mass flow rate |
| `raw_cfd_samples_216.csv` | 216 | Merged table of the four sweeps with a unified sample ID (`AP-xxx`, etc.) and case label |
| `parametric_sweep_mass_flow_summary.xlsx` | — | Summary statistics of the four parametric sweeps |

### 02_augmented — augmented training set

| File | Description |
| --- | --- |
| `augmented_training_set_1296.csv` | Training set after distribution-preserving data augmentation. The 150 original training samples are expanded to 1296 (363 / 363 / 285 / 285 for the four cases). Columns: `pin`, `pann`, `d`, `y`, `cond`, `source_sid`, `is_synth`, `level`, `w`, `deq`, `lam`, `theta` |

### 03_model_training — split, metrics and predictions

| File | Related item in the paper |
| --- | --- |
| `train_test_split_216.csv` | Stratified 150 / 66 training–test split (random seed 42) |
| `tables5_8_final_summary.csv` | Mean and standard deviation of the original and augmented training sets (Tables 5–8) |
| `table9_synthetic_samples.csv` | Eight representative synthetic samples with CFD re-check (Table 9) |
| `table10_final.csv` | Ten-seed model performance, mean and standard deviation (Table 10) |
| `table11_hyperparameters.csv` | Final hyperparameters of the five models (Table 11) |
| `fig21_convergence_last_epoch.csv` | Training / test MSE at the last (600th) boosting round (Figure 21) |
| `rerun/metrics_seed42.csv` | Per-case metrics of all models, seed 42 |
| `rerun/pred_train.csv`, `rerun/pred_test.csv` | Predicted vs. true values for the training and test sets |
| `rerun/heat_r2.csv` | Single-feature R² heat map of the five models |
| `rerun/single_feature_all.csv` | Full single-feature predictive-ability scan |

### 04_flow_profiles — flow-field profiles

| File | Figure |
| --- | --- |
| `fig05_diameter_leak_axis_pressure.csv`, `fig06_diameter_leak_axis_velocity.csv` | Fig. 5, Fig. 6 — pressure / velocity along the leak-hole axis for different diameters |
| `fig08_crack_centerline_pressure.csv`, `fig09_crack_centerline_velocity.csv` | Fig. 8, Fig. 9 — profiles along the crack centerline |
| `fig11_ellipticity_axis_pressure.csv`, `fig12_ellipticity_axis_velocity.csv` | Fig. 11, Fig. 12 — axis profiles for different ellipticity ratios |
| `fig14_angle_tubing_wall_pressure.csv`, `fig15_angle_tubing_wall_velocity.csv` | Fig. 14, Fig. 15 — tubing outer-wall profiles for different inclination angles |
| `figS1`–`figS4` | Supplementary outlet profiles of the leak hole (diameter and crack cases) |

### 05_validation — model validation

| File | Related item in the paper |
| --- | --- |
| `fig02_three_property_models.csv` | Fig. 2 — gas density and mass flow rate predicted with the ideal-gas, PR and GERG-2008 property models |
| `fig03_theoretical_validation.csv` | Fig. 3 — comparison between CFD and the theoretical isentropic solution |
| `table04_grid_independence.csv` | Table 4 — seven mesh sizes used in the grid-independence study |

## Code

| File | Purpose |
| --- | --- |
| `revise_pipeline.py` | Shared data loading, stratified split, data augmentation, model training and the explicit `C0` correction model. Running it reproduces the ten-seed protocol and writes results to `results/revise_pipeline/` |
| `final_run2.py` | Final 1296-sample protocol; produces the metrics, predictions and the explicit `C0` coefficients reported in the paper (`results/final_run2/`) |
| `tune_fair.py` | Hyperparameter search under an identical budget and candidate grid for GBR / XGBoost / LightGBM (`results/tune_fair/`) |
| `make_figures.py`, `make_figures_part2.py` | Regenerate the model-performance figures from the prediction files (`figures/`) |

### Reproducing the results

```bash
pip install numpy pandas scipy scikit-learn xgboost lightgbm matplotlib openpyxl
cd code
python final_run2.py        # numbers reported in the manuscript
python revise_pipeline.py    # ten-seed statistics and the augmented training set
python make_figures.py       # figures 3-1 to 3-4
python make_figures_part2.py # single-column versions of the same figures
```

`tune_fair.py` is only needed if the hyperparameter search is to be repeated; the selected
configurations are already listed in `data/03_model_training/table11_hyperparameters.csv`.

All scripts resolve paths relative to the repository root, so they can be run from any working
directory. Randomized steps are controlled by explicit seeds (`42` for the main protocol).
The figure scripts use the `SimHei` font for the Chinese panel labels; please install or alias
a CJK font, or edit `rcParams["font.sans-serif"]`, if it is not available on your system.

## License

- Data (`data/`): Creative Commons Attribution 4.0 International (CC BY 4.0).
- Code (`code/`): MIT License.

## Citation

If you use these data or code, please cite the article:

> Ding, L., Guo, J., Wang, Y., Liu, H., Li, S., & An, Z. XGBoost-Based Prediction Model for
> Tubing Leakage Flow Rate in HPHT Gas Wells. *Energy Sources, Part A: Recovery, Utilization,
> and Environmental Effects*.
