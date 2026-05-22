"""
Shared utilities for the per-model training scripts.

Reads the per-year NetCDFs produced by `prepare_data.py` and exposes:
    load_year(year)             -> xr.Dataset
    stack_features(ds, anom)    -> (X, y, mask)  flattened to (N, F)
    assemble(years, anom, ...)  -> (X, y) concatenated across years (only valid)
    always_zero_mask(years)     -> bool grid (True where EDGAR == 0 in every year)
    write_prediction_grid(...)  -> writes gridded prediction NetCDF
    save_train_test_csvs(...)   -> writes train/test CSV with y_true, y_pred, lat, lon
    metrics_grid(...)           -> evaluation dict over the Africa grid

The selected best CH4 anomaly (from the previous experiment) is `domain`,
so we default to that everywhere; the other variables remain available.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import config as C

EPS = 1e-12                       # back-compat: emissions epsilon (tonnes/cell/year)
DEFAULT_ANOM = 'ch4_anom_domain'

# ---------------- Target registry ---------------- #
# Maps the user-facing target name to the variable stored inside
# `training_data_<year>.nc` plus its physical units and a numerical
# epsilon used in the log10 transform (so log(0) is finite).
TARGET_VARS  = {'emissions': 'edgar_emi',         'flux': 'edgar_flux'}
TARGET_UNITS = {'emissions': 'tonnes/cell/year',  'flux': 'kg m-2 s-1'}
EPS_MAP      = {'emissions': 1e-12,               'flux': 1e-15}


def target_var(target: str = None) -> str:
    return TARGET_VARS[target or C.TARGET]


def target_units(target: str = None) -> str:
    return TARGET_UNITS[target or C.TARGET]


def eps_for(target: str = None) -> float:
    return EPS_MAP[target or C.TARGET]


# ---------------------------------------------------------------------------
def load_year(year: int) -> xr.Dataset:
    return xr.open_dataset(C.DATA_DIR / f'training_data_{year}.nc')


def feature_stack(ds: xr.Dataset, anom_var: str = DEFAULT_ANOM) -> np.ndarray:
    """Return (NY, NX, F) feature stack in C.FEATURES order."""
    lat1d = ds['lat'].values
    lon1d = ds['lon'].values
    lat2d, lon2d = np.meshgrid(lat1d, lon1d, indexing='ij')
    feats = {
        'ch4_anomaly': ds[anom_var].values,
        'u'          : ds['u'].values,
        'v'          : ds['v'].values,
        'windspeed'  : ds['windspeed'].values,
        'blh'        : ds['blh'].values,
        'population' : ds['population'].values,
        'lat'        : lat2d.astype(np.float32),
        'lon'        : lon2d.astype(np.float32),
    }
    return np.stack([feats[k] for k in C.FEATURES], axis=-1)


def stack_features(ds: xr.Dataset, anom_var: str = DEFAULT_ANOM,
                   target: str = None):
    X3d = feature_stack(ds, anom_var)
    africa = ds['africa_mask'].values.astype(bool)
    tvar   = target_var(target)
    if tvar not in ds:
        raise KeyError(
            f"Variable {tvar!r} (target={target or C.TARGET!r}) not found in NetCDF. "
            "Did you regenerate the training files? For 'flux' you must run "
            "`prepare_data.py --add-flux` (or rerun the full prep).")
    targ   = ds[tvar].values

    flat_X = X3d.reshape(-1, X3d.shape[-1])
    flat_y = targ.reshape(-1)
    flat_m = africa.reshape(-1) & np.isfinite(flat_X).all(axis=1) & np.isfinite(flat_y)
    return flat_X, flat_y, flat_m


def assemble(years, anom_var: str = DEFAULT_ANOM,
             drop_zero: bool | None = None,
             skip_zero: bool | None = None,
             return_coords: bool = False, target: str = None,
             min_target: float | None = None):
    """Concatenate per-year flat samples that fall within Africa.

    Two independent filters (both default-controlled by config.py):

    skip_zero : bool, default = config.SKIP_ZERO_TRAIN  (True)
        If True, drop cells whose EDGAR target == 0.
    min_target : float, default = config.MIN_TARGET[target]  (0)
        If > 0, additionally drop cells with 0 < EDGAR <= min_target
        (noise-floor filter).  Set 0 to disable.

    `drop_zero` is a back-compat alias for `skip_zero`.
    """
    tgt = target or C.TARGET
    if skip_zero is None:
        skip_zero = C.SKIP_ZERO_TRAIN if drop_zero is None else bool(drop_zero)
    if min_target is None:
        min_target = C.MIN_TARGET.get(tgt, 0.0)

    Xs, ys, lats, lons, yrs = [], [], [], [], []
    for y in years:
        ds = load_year(y)
        X, targ_arr, m = stack_features(ds, anom_var, target=target)
        if skip_zero:
            m = m & (targ_arr > 0.0)
        if min_target and min_target > 0.0:
            m = m & (targ_arr >= min_target)
        Xs.append(X[m])
        ys.append(targ_arr[m])
        if return_coords:
            lat2d, lon2d = np.meshgrid(ds['lat'].values, ds['lon'].values, indexing='ij')
            lats.append(lat2d.ravel()[m])
            lons.append(lon2d.ravel()[m])
            yrs.append(np.full(int(m.sum()), y, dtype=np.int32))
    X = np.concatenate(Xs)
    Y = np.concatenate(ys)
    if return_coords:
        return X, Y, np.concatenate(lats), np.concatenate(lons), np.concatenate(yrs)
    return X, Y


def train_test_split_by_year(X, y, lat, lon, yr, test_frac: float = 0.20, seed: int = 0):
    """Random train/test split *within* the supplied training years, stratified by year so
    that every year contributes proportionally to both subsets.
    Returns (Xtr, ytr, lat_tr, lon_tr, yr_tr, Xte, yte, lat_te, lon_te, yr_te)."""
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for y_val in np.unique(yr):
        sel = np.where(yr == y_val)[0]
        rng.shuffle(sel)
        cut = int(round((1.0 - test_frac) * sel.size))
        tr_idx.append(sel[:cut]); te_idx.append(sel[cut:])
    tr = np.concatenate(tr_idx); te = np.concatenate(te_idx)
    rng.shuffle(tr); rng.shuffle(te)
    return (X[tr], y[tr], lat[tr], lon[tr], yr[tr],
            X[te], y[te], lat[te], lon[te], yr[te])


def always_zero_mask(years, target: str = None) -> np.ndarray:
    tvar = target_var(target)
    m = None
    for y in years:
        ds = load_year(y)
        z = ds[tvar].values <= 0
        m = z if m is None else (m & z)
    return m.astype(bool)


# ---------------------------------------------------------------------------
def metrics_grid(pred: np.ndarray, truth: np.ndarray, africa: np.ndarray,
                 target: str = None) -> dict:
    eps = eps_for(target)
    m = africa & np.isfinite(pred) & np.isfinite(truth)
    yt, yp = truth[m], pred[m]
    ytl, ypl = np.log10(yt + eps), np.log10(yp + eps)
    return {
        'rmse_log10':  float(np.sqrt(mean_squared_error(ytl, ypl))),
        'mae_log10':   float(mean_absolute_error(ytl, ypl)),
        'r2_log10':    float(r2_score(ytl, ypl)),
        'rmse':        float(np.sqrt(mean_squared_error(yt, yp))),
        'mae':         float(mean_absolute_error(yt, yp)),
        'mean_bias':   float(np.mean(yp - yt)),
        'pearson_r':   float(np.corrcoef(yt, yp)[0, 1]) if yt.size > 1 else np.nan,
        'n_pixels':    int(m.sum()),
        'target':      target or C.TARGET,
        'units':       target_units(target),
    }


def write_prediction_grid(pred_grid: np.ndarray, template_ds: xr.Dataset,
                          model_name: str, anom: str = 'domain',
                          target: str = None,
                          pred_log_grid: np.ndarray | None = None,
                          pred_uncertainty_grid: np.ndarray | None = None,
                          uncertainty_description: str | None = None) -> Path:
    """Write the 2024 prediction NetCDF.

    Parameters
    ----------
    pred_grid : (NY, NX) array, linear units
    pred_log_grid : optional (NY, NX) array — the RAW model log10 output
        (preferred; avoids round-trip clipping at very negative predictions).
        If None, log10 is re-derived from `pred_grid` using `log10(x + eps)`.
    """
    target = target or C.TARGET
    tvar   = target_var(target)
    units  = target_units(target)
    eps    = eps_for(target)

    coords = {'lat': template_ds['lat'], 'lon': template_ds['lon']}
    africa = template_ds['africa_mask'].values.astype(bool)

    pred_da = xr.DataArray(
        pred_grid, dims=('lat', 'lon'), coords=coords, name=f'ch4_{target}_pred',
        attrs={'units': units, 'model': model_name, 'anomaly': anom, 'target': target},
    )
    truth_da = template_ds[tvar]

    # ---- log10 fields ----
    if pred_log_grid is not None:
        # Raw model output — no round-trip.
        pred_log_arr = np.where(africa, pred_log_grid, np.nan).astype(np.float32)
        pred_log_units = f'log10({units})'
        pred_log_desc  = f'raw model log10 prediction of {target} (no round-trip)'
    else:
        pred_log_arr = np.log10(np.where(np.isfinite(pred_grid), pred_grid, np.nan) + eps)
        pred_log_arr = np.where(africa, pred_log_arr, np.nan).astype(np.float32)
        pred_log_units = f'log10({units} + {eps:g})'
        pred_log_desc  = f'log10 of predicted {target} (eps={eps:g}, derived from linear)'

    truth_log_arr = np.log10(np.where(np.isfinite(truth_da.values), truth_da.values, np.nan) + eps)
    truth_log_arr = np.where(africa, truth_log_arr, np.nan).astype(np.float32)

    pred_log_da = xr.DataArray(
        pred_log_arr, dims=('lat', 'lon'), coords=coords, name=f'ch4_{target}_pred_log10',
        attrs={'units': pred_log_units, 'model': model_name,
               'anomaly': anom, 'target': target,
               'description': pred_log_desc},
    )
    truth_log_da = xr.DataArray(
        truth_log_arr, dims=('lat', 'lon'), coords=coords, name=f'edgar_{target}_log10',
        attrs={'units': f'log10({units} + {eps:g})', 'target': target,
               'description': f'log10 of EDGAR {target} (eps={eps:g} added before log)'},
    )

    out = xr.Dataset({
        'pred':            pred_da,
        'pred_log10':      pred_log_da,
        'edgar_truth':     truth_da,
        'edgar_log10':     truth_log_da,
        'africa_mask':     template_ds['africa_mask'],
    })
    if pred_uncertainty_grid is not None:
        unc_arr = np.where(africa, pred_uncertainty_grid, np.nan).astype(np.float32)
        unc_desc = uncertainty_description or 'prediction uncertainty in log10 space'
        out['pred_uncertainty'] = xr.DataArray(
            unc_arr, dims=('lat', 'lon'), coords=coords,
            attrs={'units': f'log10({units})', 'model': model_name,
                   'description': unc_desc},
        )
    p = C.OUTPUT_DIR / f'predictions_2024_{model_name}_{target}.nc'
    enc = {v: {'zlib': True, 'complevel': 4} for v in out.data_vars}
    out.to_netcdf(p, encoding=enc)
    return p


def save_pred_csv(path: Path, y_true: np.ndarray, y_pred: np.ndarray,
                  lat=None, lon=None, year=None, target: str = None):
    eps = eps_for(target)
    df = pd.DataFrame({
        'y_true':       np.asarray(y_true),
        'y_pred':       np.asarray(y_pred),
        'y_true_log10': np.log10(np.asarray(y_true) + eps),
        'y_pred_log10': np.log10(np.asarray(y_pred) + eps),
    })
    if lat is not None: df['lat']  = lat
    if lon is not None: df['lon']  = lon
    if year is not None: df['year'] = year
    df.to_csv(path, index=False)
    return path


def predict_grid_for_2024(model, anom_var: str, predict_fn=None,
                          azm_mask: np.ndarray | None = None,
                          target: str = None,
                          skip_zero: bool | None = None):
    """Run a sklearn-style model on the 2024 grid.

    skip_zero : bool, default = config.SKIP_ZERO_PREDICT  (True)
        If True, do NOT evaluate the model at cells where EDGAR_2024 == 0;
        write 0.0 in the output grid for those cells instead.

    Returns
    -------
    pred_lin_grid : (NY, NX) float32 — predictions back-transformed to linear units
    pred_log_grid : (NY, NX) float32 — RAW model log10 output (no round-trip);
                    NaN at zero/skipped cells (no model prediction there).
    ds24          : xarray Dataset for 2024 (template)
    """
    target = target or C.TARGET
    tvar   = target_var(target)
    if skip_zero is None:
        skip_zero = C.SKIP_ZERO_PREDICT
    ds24 = load_year(2024)
    X24, y24, m24 = stack_features(ds24, anom_var, target=target)

    # Optionally exclude EDGAR_2024==0 cells from being run through the model.
    zero_mask_flat = (y24 == 0.0)
    if skip_zero:
        m24 = m24 & ~zero_mask_flat

    if predict_fn is None:
        pred_log = model.predict(X24[m24])
    else:
        pred_log = predict_fn(X24[m24])
    pred_lin = (10 ** pred_log).astype(np.float32)

    shape = ds24[tvar].shape
    africa = ds24['africa_mask'].values.astype(bool)

    out_lin = np.full(X24.shape[0], np.nan, dtype=np.float32)
    out_lin[m24] = pred_lin
    out_lin = out_lin.reshape(shape)

    out_log = np.full(X24.shape[0], np.nan, dtype=np.float32)
    out_log[m24] = pred_log.astype(np.float32)
    out_log = out_log.reshape(shape)

    # Force-zero where EDGAR_2024 == 0 (the cells we just skipped),
    # plus any cell flagged by the always-zero mask.
    if skip_zero:
        out_lin = np.where(zero_mask_flat.reshape(shape), 0.0, out_lin)
    if azm_mask is not None:
        out_lin = np.where(azm_mask, 0.0, out_lin)
        # Leave out_log as NaN at always-zero cells (no model prediction there).
    out_lin = np.where(africa, out_lin, np.nan)
    out_log = np.where(africa, out_log, np.nan)
    return out_lin, out_log, ds24
