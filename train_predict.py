"""
Train ML models on 2019-2023 and predict 2024 CH4 emissions over Africa.

Reads:  DATA_DIR / training_data_<year>.nc  (produced by prepare_data.py)
Writes: OUTPUT_DIR / predictions_2024_<model>_<anom>.nc
        OUTPUT_DIR / metrics.csv
        MODEL_DIR  / <model>_<anom>.{pkl,pt}

Targets log10 of EDGAR emissions (tonnes / cell / year) on cells where
EDGAR > 0 in the training data; cells that are zero in *every* training year
are forced to zero in the prediction (the "always-zero" mask).

Three models:
    1. XGBoost (gradient-boosted trees)
    2. Random Forest
    3. PyTorch MLP (deep learning)
"""

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as C

torch.manual_seed(0)
np.random.seed(0)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'[device] {DEVICE}')

EPS = 1e-12  # tiny offset to avoid log10(0) — only used for log transform


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def load_year(year: int) -> xr.Dataset:
    f = C.DATA_DIR / f'training_data_{year}.nc'
    return xr.open_dataset(f)


def stack_features(ds: xr.Dataset, anom_var: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, valid_mask) flattened to (N, F)."""
    feats = {
        'ch4_anomaly': ds[anom_var].values,
        'u'          : ds['u'].values,
        'v'          : ds['v'].values,
        'windspeed'  : ds['windspeed'].values,
        'blh'        : ds['blh'].values,
        'population' : ds['population'].values,
    }
    africa = ds['africa_mask'].values.astype(bool)
    edgar  = ds['edgar_emi'].values

    X = np.stack([feats[k] for k in C.FEATURES], axis=-1)         # (NY, NX, F)
    flat_X = X.reshape(-1, X.shape[-1])
    flat_y = edgar.reshape(-1)
    flat_m = africa.reshape(-1) & np.isfinite(flat_X).all(axis=1) & np.isfinite(flat_y)
    return flat_X, flat_y, flat_m


def assemble(years: list[int], anom_var: str, drop_zero: bool):
    Xs, ys, info = [], [], []
    for y in years:
        ds = load_year(y)
        X, target, m = stack_features(ds, anom_var)
        if drop_zero:
            m = m & (target > 0)
        Xs.append(X[m])
        ys.append(target[m])
        info.append((y, int(m.sum())))
    print(f'  [assemble {anom_var}] per-year valid samples: {info}')
    return np.concatenate(Xs), np.concatenate(ys)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_xgb():
    return xgb.XGBRegressor(
        n_estimators=600, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        tree_method='hist', n_jobs=-1, random_state=0,
        objective='reg:squarederror',
    )


def make_rf():
    return RandomForestRegressor(
        n_estimators=300, max_depth=20, min_samples_leaf=5,
        n_jobs=-1, random_state=0,
    )


class MLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 128),    nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),     nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xva, yva, epochs=80, batch=4096, lr=1e-3):
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr).astype(np.float32)
    Xva_s = scaler.transform(Xva).astype(np.float32)

    model = MLP(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    loss_fn = nn.SmoothL1Loss()

    tr_ds = TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr.astype(np.float32)))
    tr_dl = DataLoader(tr_ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=False)
    Xva_t = torch.from_numpy(Xva_s).to(DEVICE)
    yva_t = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)

    best = (1e18, None)
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for xb, yb in tr_dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * xb.size(0); n += xb.size(0)
        model.eval()
        with torch.no_grad():
            vp = model(Xva_t)
            vl = loss_fn(vp, yva_t).item()
        sched.step(vl)
        if vl < best[0]:
            best = (vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if ep % 10 == 0 or ep == 1:
            print(f'    epoch {ep:3d}/{epochs}  train={tot / n:.4f}  val={vl:.4f}')

    model.load_state_dict(best[1])
    return model, scaler


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y_true_log, y_pred_log) -> dict:
    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    mae_log  = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_log   = float(r2_score(y_true_log, y_pred_log))
    yt = 10 ** y_true_log
    yp = 10 ** y_pred_log
    rmse_lin = float(np.sqrt(mean_squared_error(yt, yp)))
    bias_lin = float(np.mean(yp - yt))
    return dict(rmse_log=rmse_log, mae_log=mae_log, r2_log=r2_log,
                rmse_kgms=rmse_lin, bias_kgms=bias_lin)


# ---------------------------------------------------------------------------
# Always-zero mask (cells that are zero in *all* training years)
# ---------------------------------------------------------------------------
def always_zero_mask(years: list[int]) -> np.ndarray:
    m = None
    for y in years:
        ds = load_year(y)
        z = ds['edgar_emi'].values <= 0
        m = z if m is None else (m & z)
    return m.astype(bool)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    train_years = [y for y in C.TRAIN_YEARS if y != 2023]   # 2019-2022 train
    val_year    = 2023                                       # held-out for anomaly selection
    test_year   = 2024                                       # final prediction

    print(f'[plan] train={train_years}  val={val_year}  test={test_year}')

    azm = always_zero_mask(C.TRAIN_YEARS)
    print(f'[mask] always-zero cells (train years): {int(azm.sum())}')

    metric_rows = []

    # ----- Anomaly-method selection: train XGB on each, pick best on val -----
    print('\n=== Selecting CH4 anomaly method (XGB on val 2023) ===')
    anom_scores = {}
    for anom in C.ANOMALY_METHODS:
        var = f'ch4_anom_{anom}'
        Xtr, ytr = assemble(train_years, var, drop_zero=True)
        Xva, yva = assemble([val_year],   var, drop_zero=True)
        ytr_log, yva_log = np.log10(ytr + EPS), np.log10(yva + EPS)
        m = make_xgb(); m.fit(Xtr, ytr_log)
        pred = m.predict(Xva)
        sc = metrics(yva_log, pred)
        anom_scores[anom] = sc
        print(f'  {anom}: R2_log={sc["r2_log"]:.3f}  RMSE_log={sc["rmse_log"]:.3f}')

    best_anom = max(anom_scores, key=lambda a: anom_scores[a]['r2_log'])
    print(f'[selected anomaly method] {best_anom}')
    var = f'ch4_anom_{best_anom}'

    # ----- Final training on 2019-2023 with chosen anomaly -----
    print(f'\n=== Final training (2019-2023) using anomaly={best_anom} ===')
    X_all, y_all = assemble(C.TRAIN_YEARS, var, drop_zero=True)
    y_all_log = np.log10(y_all + EPS)

    # internal val split for MLP early stopping
    rng = np.random.default_rng(0)
    perm = rng.permutation(X_all.shape[0])
    cut  = int(0.9 * len(perm))
    tr_i, va_i = perm[:cut], perm[cut:]

    # ----- 2024 input grid -----
    ds24 = load_year(test_year)
    X24, y24, m24 = stack_features(ds24, var)
    edgar24_full = ds24['edgar_emi'].values
    africa24 = ds24['africa_mask'].values.astype(bool)
    azm24 = azm                                               # cell-level mask

    out_shape = edgar24_full.shape

    models = {
        'xgboost':       lambda: make_xgb(),
        'random_forest': lambda: make_rf(),
    }

    for name, factory in models.items():
        print(f'\n--- {name} ---')
        m = factory()
        m.fit(X_all, y_all_log)
        joblib.dump(m, C.MODEL_DIR / f'{name}_{best_anom}.pkl')

        pred_log = m.predict(X24[m24])
        pred_lin = 10 ** pred_log

        # Re-assemble onto grid
        pred_grid = np.full(X24.shape[0], np.nan, dtype=np.float32)
        pred_grid[m24] = pred_lin
        pred_grid = pred_grid.reshape(out_shape)
        # apply always-zero mask
        pred_grid = np.where(azm24, 0.0, pred_grid)
        # outside Africa -> NaN
        pred_grid = np.where(africa24, pred_grid, np.nan)

        sc = evaluate_grid(pred_grid, edgar24_full, africa24)
        sc.update(model=name, anomaly=best_anom)
        metric_rows.append(sc)
        write_prediction(pred_grid, ds24, name, best_anom)

    # ----- MLP -----
    print('\n--- mlp (PyTorch) ---')
    Xtr, ytr = X_all[tr_i], y_all_log[tr_i]
    Xva, yva = X_all[va_i], y_all_log[va_i]
    mlp, scaler = train_mlp(Xtr, ytr, Xva, yva)
    torch.save({'state_dict': mlp.state_dict(),
                'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_},
               C.MODEL_DIR / f'mlp_{best_anom}.pt')

    Xp = scaler.transform(X24[m24]).astype(np.float32)
    mlp.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, Xp.shape[0], 65536):
            xb = torch.from_numpy(Xp[i:i + 65536]).to(DEVICE)
            preds.append(mlp(xb).cpu().numpy())
        pred_log = np.concatenate(preds)
    pred_lin = 10 ** pred_log

    pred_grid = np.full(X24.shape[0], np.nan, dtype=np.float32)
    pred_grid[m24] = pred_lin
    pred_grid = pred_grid.reshape(out_shape)
    pred_grid = np.where(azm24, 0.0, pred_grid)
    pred_grid = np.where(africa24, pred_grid, np.nan)

    sc = evaluate_grid(pred_grid, edgar24_full, africa24)
    sc.update(model='mlp', anomaly=best_anom)
    metric_rows.append(sc)
    write_prediction(pred_grid, ds24, 'mlp', best_anom)

    # ----- Save metrics -----
    df = pd.DataFrame(metric_rows)
    out = C.OUTPUT_DIR / 'metrics.csv'
    df.to_csv(out, index=False)
    print('\n[metrics]\n', df.to_string(index=False))
    print(f'[saved] {out}')

    with open(C.OUTPUT_DIR / 'anomaly_selection.json', 'w') as f:
        json.dump({'selected': best_anom, 'scores': anom_scores}, f, indent=2)


def evaluate_grid(pred: np.ndarray, truth: np.ndarray, africa: np.ndarray) -> dict:
    """Evaluate prediction vs EDGAR truth over Africa, including zeros."""
    m = africa & np.isfinite(pred) & np.isfinite(truth)
    yt = truth[m]; yp = pred[m]
    # log10 with EPS so zeros are handled equally on both sides
    ytl = np.log10(yt + EPS); ypl = np.log10(yp + EPS)
    out = {
        'rmse_log10':   float(np.sqrt(mean_squared_error(ytl, ypl))),
        'mae_log10':    float(mean_absolute_error(ytl, ypl)),
        'r2_log10':     float(r2_score(ytl, ypl)),
        'rmse_t':       float(np.sqrt(mean_squared_error(yt, yp))),
        'mae_t':        float(mean_absolute_error(yt, yp)),
        'mean_bias_t':  float(np.mean(yp - yt)),
        'pearson_r':    float(np.corrcoef(yt, yp)[0, 1]) if yt.size > 1 else np.nan,
        'n_pixels':     int(m.sum()),
    }
    return out


def write_prediction(pred: np.ndarray, template: xr.Dataset, model: str, anom: str):
    da = xr.DataArray(pred, dims=('lat', 'lon'),
                      coords={'lat': template['lat'], 'lon': template['lon']},
                      name='ch4_emission_pred',
                      attrs={'units': 'tonnes/cell/year', 'model': model, 'anomaly_method': anom})
    truth = template['edgar_emi']
    out = xr.Dataset({'pred': da, 'edgar_truth': truth, 'africa_mask': template['africa_mask']})
    p = C.OUTPUT_DIR / f'predictions_2024_{model}_{anom}.nc'
    enc = {v: {'zlib': True, 'complevel': 4} for v in out.data_vars}
    out.to_netcdf(p, encoding=enc)
    print(f'  written {p}')


if __name__ == '__main__':
    main()
