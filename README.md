# CH4 Emission Model — Africa

End-to-end machine-learning pipeline that estimates anthropogenic CH₄ emissions
over Africa from satellite observations and reanalysis data, trained against
EDGAR v2025 inventory and validated on an unseen year.

- **Domain**  : Africa, lon ∈ [−20°, 55°], lat ∈ [−40°, 40°]
- **Grid**    : 0.1° × 0.1° (NY = 800, NX = 750), aligned to EDGAR
- **Train**   : 2019–2023 (stratified-by-year 80/20 train/test split)
- **Predict** : 2024 (full-grid, also used as unseen-year evaluation)
- **Targets** : `emissions` (tonnes/cell/year) **or** `flux` (kg m⁻² s⁻¹)
- **Models**  : XGBoost, Random Forest, CNN, CNN-LSTM

---

## 1. Repository layout

```
ch4_emission_model/
├── config.py                 # paths, grid, features, target, skip-zero & noise-floor flags
├── common.py                 # data loaders, splitter, metrics, CSV/NetCDF writers
├── prepare_data.py           # build per-year NetCDF stacks (TROPOMI + ERA5 + LandScan + EDGAR)
├── xgboost_model.py          # XGBoost + 9-stage sequential GridSearchCV tuning
├── random_forest_model.py    # Random Forest + 5-stage sequential tuning
├── cnn_model.py              # per-pixel CNN (9×9 patches) + 5-stage tuning
├── cnn_lstm_model.py         # CNN-LSTM (T=3 yr window, 9×9 patches) + 5-stage tuning
├── slurm_xgboost_emissions.sh
├── slurm_random_forest_emissions.sh
├── slurm_cnn_emissions.sh
├── slurm_cnn_lstm_emissions.sh
├── data/                     # training_data_<year>.nc (built by prepare_data.py)
├── models/                   # saved models (xgboost_<target>.pkl, ..._<target>.pt)
└── outputs/
    ├── xgboost/<target>/     # tuning_*.csv, best_params_*.json, train/test_pred_*.csv, metrics_*.csv
    ├── random_forest/<target>/
    ├── cnn/<target>/
    ├── cnn_lstm/<target>/
    └── predictions_2024_<model>_<target>.nc
```

`<target>` is either `emissions` or `flux`.

---

## 2. Input datasets

| Dataset | Variable used | Native resolution | Source path |
|---|---|---|---|
| TROPOMI WFMD (daily L2) | column-averaged dry-air XCH₄ (`xch4`, QA == 0) | ~0.1°, swath | `shared/farhan/datasets/tropomi_wfmd` |
| ERA5 monthly | `u10`, `v10`, `windspeed`, `blh` | 0.25° | `shared/datasets/era5_monthly_wind/era5_wind_2019_2024.nc` |
| LandScan annual | population count | ~30 arc-sec | `shared/datasets/landscan` |
| EDGAR v2025 GHG / CH₄ totals | `emissions` (tonnes/cell/yr) | 0.1° | `shared/datasets/edgar_emissions/ch4_total_emissions` |
| EDGAR v2025 GHG / CH₄ flux | `fluxes` (kg m⁻² s⁻¹) | 0.1° | `shared/datasets/edgar_emissions/ch4_flux` |
| Africa boundary | shapefile mask | vector | `shared/.../shp/african_boundary.shp` |

All inputs are reprojected/aligned to the common 0.1° target grid in
`prepare_data.py`.

---

## 3. Features

Stored in each `data/training_data_<year>.nc` and consumed in this order
(see `config.FEATURES`):

| # | name | description |
|---|---|---|
| 1 | `ch4_anomaly` | TROPOMI XCH₄ minus domain median (default; see anomaly variants below) |
| 2 | `u` | ERA5 10 m u-wind |
| 3 | `v` | ERA5 10 m v-wind |
| 4 | `windspeed` | √(u² + v²) |
| 5 | `blh` | ERA5 boundary-layer height |
| 6 | `population` | LandScan population (sum-resampled to 0.1°) |
| 7 | `lat` | latitude broadcast to 2-D |

CH₄ anomaly variants stored in the NetCDF (the model uses `ch4_anom_domain`
by default — best R²log on validation):

- `ch4_anom_domain`  – per-year domain-median subtraction
- `ch4_anom_latband` – per-year latitude-band median subtraction
- `ch4_anom_spatial` – local-window spatial residual

Add longitude as a feature by simply appending `'lon'` to `config.FEATURES`
(the loader already broadcasts it).

---

## 4. Targets

Two interchangeable training targets, selected at runtime via the
`CH4_TARGET` environment variable:

| `CH4_TARGET` | NetCDF var | Units | log10 epsilon |
|---|---|---|---|
| `emissions` *(default)* | `edgar_emi`  | tonnes / cell / year | 1e-12 |
| `flux`                   | `edgar_flux` | kg m⁻² s⁻¹           | 1e-15 |

Training minimises loss in `log10(target + ε)` space and back-transforms
predictions to linear units before writing.  Metrics are reported in both
spaces (`*_log10` and linear `rmse`/`mae`).

---

## 4b. Skip-zero & noise-floor filters

Two independent filters, both controllable via env vars or per-call kwargs:

| Setting | Default | Effect |
|---|---|---|
| `SKIP_ZERO_TRAIN`   | **True**  | drop `EDGAR == 0` cells from training |
| `SKIP_ZERO_PREDICT` | **True**  | at 2024 inference, do **not** evaluate the model on `EDGAR_2024 == 0` cells; **paste 0.0** in the output grid for those cells |
| `MIN_TARGET['emissions']` | `0.0` (off) | if `> 0`, drop training cells with `0 < EDGAR ≤ MIN_TARGET` (noise-floor filter, removes EDGAR's discrete background country values) |
| `MIN_TARGET['flux']`      | `0.0` (off) | same for flux |

Defaults: small values (e.g. EDGAR = 0.3 t/yr) are **kept** in training;
zero cells are **skipped** in both training and prediction and pasted back
as **0.0** in the final output.

### Override via environment variables

```bash
# defaults (zeros skipped, small values kept)
.venv/bin/python xgboost_model.py

# also drop the noise floor (≤ 1 t/yr) from training
CH4_MIN_EMISSIONS=1.0 .venv/bin/python xgboost_model.py

# include zero-EDGAR cells in training too
CH4_SKIP_ZERO_TRAIN=0 .venv/bin/python xgboost_model.py

# let the model predict on EDGAR_2024==0 cells (don't force-zero them)
CH4_SKIP_ZERO_PREDICT=0 .venv/bin/python xgboost_model.py

# flux target with custom noise floor
CH4_TARGET=flux CH4_MIN_FLUX=1e-12 .venv/bin/python xgboost_model.py
```

Accepted truthy values for the boolean flags: `1`, `true`, `yes`, `y`, `on`
(case-insensitive).  Anything else is treated as false.

### Override per-call (programmatic)

```python
X, y       = CM.assemble(C.TRAIN_YEARS, skip_zero=False, min_target=0)        # keep all cells
X, y       = CM.assemble(C.TRAIN_YEARS, skip_zero=True,  min_target=2.5)      # custom floor
pred, plog, ds = CM.predict_grid_for_2024(model, ANOM, skip_zero=False)        # predict everywhere
```

`assemble(..., drop_zero=True)` is still accepted as a backward-compatible
alias for `skip_zero`.

---

## 5. Setup

```bash
cd /home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model

# project venv (already created)
.venv/bin/python --version          # Python 3.11
.venv/bin/pip list | grep -E 'xarray|xgboost|torch|scikit-learn'
```

Key packages already installed: `xarray`, `numpy`, `pandas`, `geopandas`,
`rasterio`, `rioxarray`, `xgboost`, `scikit-learn`, `torch` (CPU),
`netCDF4`, `tqdm`, `matplotlib`, `dask`, `joblib`.

---

## 6. Build the training data

Only required once (or when source data changes).

```bash
# Full build — TROPOMI gridding is slow.
.venv/bin/python prepare_data.py 2019 2020 2021 2022 2023 2024
# (no args -> all years in C.ALL_YEARS)
```

If the per-year NetCDFs already exist and you only want to **add the flux
target** without re-gridding TROPOMI:

```bash
.venv/bin/python prepare_data.py --add-flux
```

Each `data/training_data_<year>.nc` (~17 MB) contains:
`xch4`, `xch4_count`, `ch4_anom_{domain,latband,spatial}`,
`u`, `v`, `windspeed`, `blh`, `population`,
`edgar_emi`, `edgar_flux`, `africa_mask`.

---

## 7. Train + predict

Each script runs the full pipeline:
1. assemble training features (apply `SKIP_ZERO_TRAIN` and `MIN_TARGET` filters — see §4b),
2. stratified-by-year 80/20 split,
3. sequential hyperparameter tuning on the 80% train portion (CV = 2, R² scoring),
4. final fit with best params,
5. save `train_pred_*.csv`, `test_pred_*.csv`, `metrics_*.csv`,
   `best_params_*.json`,
6. produce gridded 2024 prediction NetCDF (with `SKIP_ZERO_PREDICT` applied).

```bash
# default target = emissions
.venv/bin/python xgboost_model.py
.venv/bin/python random_forest_model.py
.venv/bin/python cnn_model.py
.venv/bin/python cnn_lstm_model.py

# train on flux instead
CH4_TARGET=flux .venv/bin/python xgboost_model.py
CH4_TARGET=flux .venv/bin/python random_forest_model.py
CH4_TARGET=flux .venv/bin/python cnn_model.py
CH4_TARGET=flux .venv/bin/python cnn_lstm_model.py
```

For cluster runs use the SLURM scripts:

```bash
sbatch slurm_xgboost_emissions.sh
sbatch slurm_random_forest_emissions.sh
sbatch slurm_cnn_emissions.sh
sbatch slurm_cnn_lstm_emissions.sh
```

### Hyperparameter grids (sequential — best param carries forward)

**XGBoost** (`xgboost_model.py`):
`n_estimators → max_depth → min_child_weight → gamma → subsample →
colsample_bytree → reg_alpha → reg_lambda → learning_rate`.

**Random Forest** (`random_forest_model.py`):
`n_estimators → max_depth → min_samples_leaf → min_samples_split → max_features`.

**CNN** (`cnn_model.py`):
`learning_rate → mlp_hidden → dropout → mlp_depth → weight_decay`.
Per-pixel 9×9 patches (7 channels); best: `lr=3e-3, hidden=1024, dropout=0.4, depth=2, wd=0`.
Tuning epochs = 25, final epochs = 100, batch = 1024.

**CNN-LSTM** (`cnn_lstm_model.py`):
`learning_rate → hidden_size → num_layers → dropout → weight_decay`.
Sliding window T = 3 years, 9×9 patches per pixel;
best: `lr=1e-2, hidden=512, layers=2, dropout=0.3, wd=1e-6`.
Tuning epochs = 25, final epochs = 100, batch = 1024.

---

## 8. Outputs

For each model `M ∈ {xgboost, random_forest, cnn, cnn_lstm}` and target `T`:

| File | Description |
|---|---|
| `outputs/M/T/best_params_M.json` | best hyperparameters after sequential search |
| `outputs/M/T/tuning_M_<param>.csv` | per-stage CV scores (one row per grid value) |
| `outputs/M/T/train_pred_M.csv` | predictions on the 80% training portion |
| `outputs/M/T/test_pred_M.csv`  | predictions on the 20% held-out portion |
| `outputs/M/T/metrics_M.csv` | two rows: `holdout_*` and `unseen_year_2024` |
| `outputs/predictions_2024_M_T.nc` | gridded 2024 prediction (see variables below) |
| `models/M_T.{pkl,pt}` | persisted final model |

2024 prediction NetCDF variables:

| Variable | Description |
|---|---|
| `pred`         | predicted, linear units (`tonnes/cell/yr` or `kg m⁻² s⁻¹`) |
| `pred_log10`   | **raw** model log10 output (no round-trip; NaN at force-zero cells) |
| `edgar_truth`  | EDGAR truth, linear units |
| `edgar_log10`  | `log10(EDGAR + ε)` |
| `africa_mask`  | bool |

Cells where `EDGAR_2024 == 0` (when `SKIP_ZERO_PREDICT=True`) and cells in
the always-zero mask are written as `0.0` in `pred` (with `NaN` in
`pred_log10`).

CSV columns (`save_pred_csv`):
`y_true, y_pred, y_true_log10, y_pred_log10, lat, lon, year`.

Metric columns (`metrics_grid` + holdout):
`rmse_log10, mae_log10, r2_log10, rmse, mae, mean_bias, pearson_r,
n_pixels, target, units, model, anomaly, split`.

> Linear metrics (`rmse`, `mae`, `mean_bias`) are in the **target's units**
> — see the `units` column of the metrics CSV.

---

## 9. Practical notes

- **No CUDA** — all PyTorch models (`cnn_model.py`, `cnn_lstm_model.py`)
  automatically use CPU. Final training is the slowest step.
- **Always-zero cells** (EDGAR == 0 in every training year) are forced to
  0 in the 2024 grid prediction (`always_zero_mask`). This is independent
  of `SKIP_ZERO_PREDICT`.
- **NaN handling** — TROPOMI gaps (~3 % of cells) get the per-feature
  finite median in the spatial models (`build_year_stack` /
  `build_year_arrays`); tabular models drop rows with any NaN feature in
  `stack_features`.
- **Reproducibility** — all splits use deterministic seeds
  (`train_test_split_by_year(seed=0)`, inner val seed = 1, torch/numpy
  seeded at module import).

---

## 10. Quick verification

```bash
.venv/bin/python -c "
import config as C, common as CM
print('TARGET =', C.TARGET, ' FEATURES =', C.FEATURES)
print('SKIP_ZERO_TRAIN  =', C.SKIP_ZERO_TRAIN)
print('SKIP_ZERO_PREDICT=', C.SKIP_ZERO_PREDICT)
print('MIN_TARGET       =', C.MIN_TARGET)
X, y, lat, lon, yr = CM.assemble(C.TRAIN_YEARS, return_coords=True)
print('rows:', X.shape, ' y range:', float(y.min()), float(y.max()))
sp = CM.train_test_split_by_year(X, y, lat, lon, yr)
print('train/test:', sp[0].shape, sp[5].shape)
"
```

Expected (default emissions target, defaults: skip zeros, no min_target floor):
```
TARGET = emissions  FEATURES = ['ch4_anomaly','u','v','windspeed','blh','population','lat']
SKIP_ZERO_TRAIN  = True
SKIP_ZERO_PREDICT= True
MIN_TARGET       = {'emissions': 0.0, 'flux': 0.0}
rows: (1110508, 7)  y range: 3.4e-10 317284.0
train/test: (888407, 7) (222101, 7)
```

---

## 11. Extending

- **Add a feature**: append the variable name to `config.FEATURES` and make
  sure it exists in each per-year NetCDF (or extend `feature_stack` in
  `common.py`).
- **Change the train/predict horizon**: edit `TRAIN_YEARS` /
  `PREDICT_YEARS` in `config.py` and rebuild the relevant NetCDFs.
- **Add a third target**: extend `TARGET_VARS`, `TARGET_UNITS`,
  `EPS_MAP` in `common.py`, and ingest the new variable in
  `prepare_data.py`.
