"""Shared configuration for CH4 emission ML modelling over Africa."""
import os
from pathlib import Path

# ---------------- Paths ---------------- #
TROPOMI_DIR = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/shared/farhan/datasets/tropomi_wfmd')
LANDSCAN_DIR = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/shared/datasets/landscan')
ERA_FILE = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/shared/datasets/era5_monthly_wind/era5_wind_2019_2024.nc')
EDGAR_DIR = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/shared/datasets/edgar_emissions/ch4_total_emissions')
EDGAR_FLUX_DIR = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/shared/datasets/edgar_emissions/ch4_flux')
AFRICA_SHP = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_monitoring/shp/african_boundary.shp')

PROJECT_DIR = Path('/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model')
DATA_DIR = PROJECT_DIR / 'data'
MODEL_DIR = PROJECT_DIR / 'models'
OUTPUT_DIR = PROJECT_DIR / 'outputs'
for _d in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- Study domain ---------------- #
# Africa bounding box (slightly padded). EDGAR is on a 0.1° grid centred at *.05.
LON_MIN, LON_MAX = -20.0, 55.0
LAT_MIN, LAT_MAX = -40.0, 40.0
RES = 0.1                                       # EDGAR native resolution

# ---------------- Time period ---------------- #
TRAIN_YEARS = [2019, 2020, 2021, 2022, 2023]
PREDICT_YEARS = [2024]
ALL_YEARS = TRAIN_YEARS + PREDICT_YEARS

# ---------------- Feature list ---------------- #
ANOMALY_METHODS = ['domain', 'latband', 'spatial']   # see prepare_data
FEATURES = ['ch4_anomaly', 'u', 'v', 'windspeed', 'blh', 'population', 'lat']

# ---------------- Target ---------------- #
# Two supported targets:
#   'emissions' : EDGAR total emissions per cell  (tonnes/cell/year)
#   'flux'      : EDGAR flux                       (kg m-2 s-1)
# Override at runtime with environment variable, e.g.
#   CH4_TARGET=flux .venv/bin/python xgboost_model.py
TARGETS = ['emissions', 'flux']
TARGET = os.environ.get('CH4_TARGET', 'emissions').lower()
assert TARGET in TARGETS, f"CH4_TARGET must be one of {TARGETS}, got {TARGET!r}"

# ---------------- Skip-zero & noise-floor filters ---------------- #
# Two independent filters:
#
#   1. SKIP_ZERO_TRAIN / SKIP_ZERO_PREDICT (default True)
#      Cells where EDGAR == 0 are excluded.  At prediction time these cells
#      are written as 0.0 in the output grid (no model evaluation).
#
#   2. MIN_TARGET (default 0  -> disabled)
#      Optional noise-floor: cells with 0 < EDGAR <= MIN_TARGET are excluded
#      from training.  Useful if you want to ignore EDGAR's discrete background
#      country-level values (which cause stripes in scatter plots).
#      At prediction time the model still predicts these cells (they are NOT
#      forced to zero), unless you also enable SKIP_ZERO_PREDICT and the cell
#      happens to be exactly zero.
#
# All four switches can be overridden via environment variables, e.g.:
#   CH4_SKIP_ZERO_TRAIN=0 CH4_MIN_EMISSIONS=1.0 ./run.sh
def _envbool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ('1', 'true', 'yes', 'y', 'on')

SKIP_ZERO_TRAIN   = _envbool('CH4_SKIP_ZERO_TRAIN',   True)
SKIP_ZERO_PREDICT = _envbool('CH4_SKIP_ZERO_PREDICT', True)

MIN_TARGET = {
    'emissions': float(os.environ.get('CH4_MIN_EMISSIONS', 0.0)),  # tonnes/cell/year
    'flux':      float(os.environ.get('CH4_MIN_FLUX',      0.0)),  # kg m-2 s-1
}
