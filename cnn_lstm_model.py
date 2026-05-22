"""
CNN-LSTM CH4-emission model.

Architecture (per pixel sample):
    Input  : tensor of shape (T, F, P, P)
             T = window length (default 3 years: current + 2 prior)
             F = 6 features (ch4_anomaly, u, v, windspeed, blh, population)
             P = patch size (default 9x9 cells, ~0.9° around the pixel)

    CNN encoder (shared across time steps):
        Conv2d(F -> 32, 3x3) BN ReLU
        Conv2d(32 -> 64, 3x3) BN ReLU MaxPool 2
        Conv2d(64 -> 96, 3x3) BN ReLU AdaptiveAvgPool(1)
        -> 96-d embedding per time step

    LSTM(96 -> H, num_layers=L, dropout=d, batch_first=True)
    -> last hidden state -> MLP(H -> H/2 -> 1) (predicts log10(EDGAR) for the *last* year)

Training tuples (sliding window, T=3, train_years=2019..2023):
    [2019,2020,2021] -> EDGAR(2021)
    [2020,2021,2022] -> EDGAR(2022)
    [2021,2022,2023] -> EDGAR(2023)

2024 prediction tuple (uses 2022,2023,2024 features):
    [2022,2023,2024] -> EDGAR(2024)

Coordinate grid search (one parameter at a time, others fixed at current best):
    learning_rate : [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    hidden_size   : [128, 256, 512]
    num_layers    : [1, 2, 3]
    dropout       : [0.1, 0.2, 0.3, 0.4, 0.5]
    weight_decay  : [1e-6, 1e-5, 1e-4, 1e-3]

Outputs (in OUTPUT_DIR/cnn_lstm/):
    tuning_cnn_lstm_<param>.csv  (one file per tuned parameter)
    best_params_cnn_lstm.json
    metrics_cnn_lstm.csv
    train_pred_cnn_lstm.csv
    test_pred_cnn_lstm.csv
    predictions_2024_cnn_lstm.nc
    MODEL_DIR/cnn_lstm.pt
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

import config as C
import common as CM

torch.manual_seed(0)
np.random.seed(0)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'[device] {DEVICE}')

OUT_DIR = C.OUTPUT_DIR / 'cnn_lstm' / C.TARGET
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANOM = 'ch4_anom_domain'
TARGET = C.TARGET
EPS    = CM.eps_for(TARGET)
UNITS  = CM.target_units(TARGET)

# ---------------- Settings ----------------
T_WINDOW   = 3
PATCH      = 9            # 9x9 cells; half = 4
SUBSAMPLE  = 1.0          # fraction of training pixels per epoch (memory/speed)
BATCH_SIZE = 1024
TUNE_EPOCHS  = 25
FINAL_EPOCHS = 100
MC_SAMPLES      = 50           # Monte Carlo Dropout forward passes for uncertainty
NUM_FEATS       = len(C.FEATURES)


# ---------------------------------------------------------------------------
def build_year_stack(year, anom=ANOM):
    """Return ndarray (F, NY, NX) of features for `year`. NaNs in any feature are
    filled with the per-feature finite median to keep CNN inputs clean."""
    ds = CM.load_year(year)
    X = CM.feature_stack(ds, anom)              # (NY, NX, F)
    arr = np.transpose(X, (2, 0, 1)).astype(np.float32)  # (F, NY, NX)
    for f in range(arr.shape[0]):
        a = arr[f]
        if np.isnan(a).any():
            med = np.nanmedian(a)
            if not np.isfinite(med):
                med = 0.0
            arr[f] = np.where(np.isfinite(a), a, med).astype(np.float32)
    return arr


def build_window_arrays(end_year, anom=ANOM, t_window=T_WINDOW):
    """Stack T years of features ending at `end_year`. Returns (T, F, NY, NX)."""
    yrs = list(range(end_year - t_window + 1, end_year + 1))
    return np.stack([build_year_stack(y, anom) for y in yrs], axis=0), yrs


def extract_patches(stack_tfhw: np.ndarray, lat_idx, lon_idx, p=PATCH):
    """Vectorised patch extraction with reflect padding.
    stack_tfhw: (T, F, NY, NX); returns (N, T, F, P, P)."""
    half = p // 2
    T, F, NY, NX = stack_tfhw.shape
    pad = np.pad(stack_tfhw, ((0, 0), (0, 0), (half, half), (half, half)), mode='reflect')
    N = lat_idx.shape[0]
    out = np.empty((N, T, F, p, p), dtype=np.float32)
    for k in range(N):
        i, j = lat_idx[k], lon_idx[k]
        out[k] = pad[:, :, i:i + p, j:j + p]
    return out


def build_training_set(train_years, t_window=T_WINDOW, patch=PATCH,
                       subsample=SUBSAMPLE, anom=ANOM, rng_seed=0,
                       target=None):
    """Build (X, y, lat, lon, year) for sliding windows over train_years.

    For each end_year that has t_window-1 prior years available:
        - take Africa pixels with target(end_year) > 0
        - subsample a fraction
        - build (T, F, P, P) patch-tensor per pixel
    """
    target = target or TARGET
    tvar   = CM.target_var(target)
    skip_zero  = C.SKIP_ZERO_TRAIN
    min_target = C.MIN_TARGET.get(target, 0.0)
    rng = np.random.default_rng(rng_seed)
    end_years = [y for y in train_years if (y - t_window + 1) >= train_years[0]]
    print(f'[train windows] end_years={end_years}  skip_zero={skip_zero}  min_target={min_target}')

    Xs, ys, lats, lons, yrs = [], [], [], [], []
    for ey in end_years:
        ds_end = CM.load_year(ey)
        africa = ds_end['africa_mask'].values.astype(bool)
        targ_grid = ds_end[tvar].values
        m = africa & np.isfinite(targ_grid)
        if skip_zero:
            m = m & (targ_grid > 0.0)
        if min_target and min_target > 0.0:
            m = m & (targ_grid >= min_target)
        idx = np.argwhere(m)
        if subsample is not None and 0 < subsample < 1:
            n = max(1000, int(subsample * idx.shape[0]))
            sel = rng.choice(idx.shape[0], size=min(n, idx.shape[0]), replace=False)
            idx = idx[sel]
        lat_i, lon_i = idx[:, 0], idx[:, 1]
        lat_v = ds_end['lat'].values[lat_i]
        lon_v = ds_end['lon'].values[lon_i]
        targ  = targ_grid[lat_i, lon_i]

        stack, yrs_used = build_window_arrays(ey, anom, t_window)
        patches = extract_patches(stack, lat_i, lon_i, patch)
        Xs.append(patches); ys.append(targ); lats.append(lat_v); lons.append(lon_v)
        yrs.append(np.full(targ.shape[0], ey, dtype=np.int32))
        print(f'  end_year={ey} years={yrs_used} samples={patches.shape[0]}')

    X = np.concatenate(Xs); Y = np.concatenate(ys)
    lat = np.concatenate(lats); lon = np.concatenate(lons); yr = np.concatenate(yrs)
    return X, Y, lat, lon, yr


def build_2024_inputs(t_window=T_WINDOW, patch=PATCH, anom=ANOM, target=None):
    """Patches over every Africa pixel of 2024 for inference."""
    target = target or TARGET
    tvar   = CM.target_var(target)
    ds24 = CM.load_year(2024)
    africa = ds24['africa_mask'].values.astype(bool)
    targ_grid = ds24[tvar].values
    m = africa & np.isfinite(targ_grid)
    idx = np.argwhere(m)
    lat_i, lon_i = idx[:, 0], idx[:, 1]
    stack, yrs_used = build_window_arrays(2024, anom, t_window)   # uses 2022..2024
    patches = extract_patches(stack, lat_i, lon_i, patch)
    return patches, lat_i, lon_i, ds24, yrs_used


# ---------------------------------------------------------------------------
class CNNLSTM(nn.Module):
    def __init__(self, in_feats=NUM_FEATS, cnn_channels=None, hidden=128, num_layers=1, dropout=0.2):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [32, 64, 128]
        # Build configurable conv encoder; MaxPool inserted before the final conv block
        layers, ch_in = [], in_feats
        for i, ch_out in enumerate(cnn_channels):
            layers += [nn.Conv2d(ch_in, ch_out, 3, padding=1), nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True)]
            if i == len(cnn_channels) - 2:
                layers.append(nn.MaxPool2d(2))
            ch_in = ch_out
        layers.append(nn.AdaptiveAvgPool2d(1))
        self.cnn = nn.Sequential(*layers)
        self.emb_dim = cnn_channels[-1]
        self.lstm = nn.LSTM(self.emb_dim, hidden, num_layers=num_layers,
                            batch_first=True, dropout=(dropout if num_layers > 1 else 0.0))
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):                       # x: (N, T, F, P, P)
        N, T, Fc, P1, P2 = x.shape
        z = self.cnn(x.view(N * T, Fc, P1, P2)).view(N, T, self.emb_dim)
        out, _ = self.lstm(z)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)

    def predict_mc(self, x, n_samples=MC_SAMPLES):
        """MC Dropout inference — BN in eval mode, Dropout layers active.
        Returns (mean_log10, std_log10) tensors of shape (N,).
        """
        self.eval()  # BN uses running stats
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()  # keep Dropout stochastic
        with torch.no_grad():
            preds = torch.stack([self.forward(x) for _ in range(n_samples)], dim=0)  # (S, N)
        self.eval()  # restore fully
        return preds.mean(dim=0), preds.std(dim=0)


# ---------------------------------------------------------------------------
def standardize_patches(X, scaler=None):
    """Per-feature standardisation across N*T*P*P; returns scaled X and scaler."""
    N, T, F, P1, P2 = X.shape
    flat = X.transpose(0, 1, 3, 4, 2).reshape(-1, F)        # (N*T*P*P, F)
    if scaler is None:
        scaler = StandardScaler().fit(flat)
    flat = scaler.transform(flat).astype(np.float32)
    Xs = flat.reshape(N, T, P1, P2, F).transpose(0, 1, 4, 2, 3)
    return Xs, scaler


def fit_eval(X_tr, y_tr, X_va, y_va, *, cnn_channels=None, hidden, num_layers, dropout, lr, weight_decay=1e-5,
             epochs=TUNE_EPOCHS, batch=BATCH_SIZE, verbose=False):
    model = CNNLSTM(NUM_FEATS, cnn_channels=cnn_channels, hidden=hidden, num_layers=num_layers, dropout=dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 1e-2)
    loss_fn = nn.MSELoss()

    tr_dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                       batch_size=batch, shuffle=True, drop_last=False,
                       pin_memory=(DEVICE == 'cuda'), num_workers=2)
    Xva_t = torch.from_numpy(X_va).to(DEVICE)
    yva_t = torch.from_numpy(y_va.astype(np.float32)).to(DEVICE)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float('inf')
    last_r2 = float('nan')
    epoch_rows = []
    for ep in range(1, epochs + 1):
        model.train()
        total_tr_loss = 0.0
        n_tr = 0
        for xb, yb in tr_dl:
            xb = xb.to(DEVICE, non_blocking=True); yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            total_tr_loss += loss.item() * xb.size(0)
            n_tr += xb.size(0)
        tr_loss = total_tr_loss / n_tr if n_tr > 0 else float('nan')
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, Xva_t.shape[0], 4096):
                preds.append(model(Xva_t[i:i + 4096]))
            vp = torch.cat(preds)
            vl = loss_fn(vp, yva_t).item()
            denom = ((yva_t - yva_t.mean()) ** 2).sum().item()
            last_r2 = 1.0 - ((vp - yva_t) ** 2).sum().item() / denom if denom > 0 else float('nan')
        sched.step()
        if np.isfinite(vl) and vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        epoch_rows.append({'epoch': ep, 'train_loss': tr_loss, 'val_loss': vl, 'val_r2': last_r2})
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f'    ep {ep:3d}  train_loss={tr_loss:.4f}  val_loss={vl:.4f}  val_R2={last_r2:.3f}')
    model.load_state_dict(best_state)
    return model, best_val, last_r2, pd.DataFrame(epoch_rows)


def _split_train_val(X, y, val_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    cut = int((1 - val_frac) * len(perm))
    tr, va = perm[:cut], perm[cut:]
    return X[tr], y[tr], X[va], y[va]


def _split_train_test_by_year(X, y, lat, lon, yr, test_frac=0.20, seed=0):
    """Stratified-by-year random split inside the supplied training years."""
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for yv in np.unique(yr):
        sel = np.where(yr == yv)[0]
        rng.shuffle(sel)
        cut = int(round((1 - test_frac) * sel.size))
        tr_idx.append(sel[:cut]); te_idx.append(sel[cut:])
    tr = np.concatenate(tr_idx); te = np.concatenate(te_idx)
    rng.shuffle(tr); rng.shuffle(te)
    return (X[tr], y[tr], lat[tr], lon[tr], yr[tr],
            X[te], y[te], lat[te], lon[te], yr[te])


def main():
    print(f'[anomaly] {ANOM}  patch={PATCH}  T={T_WINDOW}  subsample={SUBSAMPLE}')
    print(f'[target]  {TARGET}  ({UNITS})  EPS={EPS}')

    # ---- build dataset (sliding windows) ----
    X, y, lat, lon, yr = build_training_set(C.TRAIN_YEARS, target=TARGET)
    print(f'[data] X {X.shape}  y {y.shape}')

    # standardise (fit on full set; reused for inference)
    X_s, scaler = standardize_patches(X)
    y_log = np.log10(y + EPS).astype(np.float32)

    # train/test split *within* 2019-2023 (stratified by year)
    (Xtr_full, ytr_full, lat_tr, lon_tr, yr_tr,
     Xte,      yte_log_arr, lat_te, lon_te, yr_te) = _split_train_test_by_year(
        X_s, y_log, lat, lon, yr, test_frac=0.20, seed=0)
    print(f'[split] train {Xtr_full.shape}  test {Xte.shape}  '
          f'(per-year test counts: { {int(yv): int((yr_te==yv).sum()) for yv in np.unique(yr_te)} })')

    # carve a small inner-val for tuning + early stopping (15% of train)
    Xtr, ytr, Xva, yva = _split_train_val(Xtr_full, ytr_full, val_frac=0.15, seed=1)
    print(f'[tune-split] inner train {Xtr.shape}  inner val {Xva.shape}')

    DEFAULTS = {
        'learning_rate': 1e-3,
        'weight_decay':  1e-5,
        'hidden_size':   256,
        'num_layers':    2,
        'dropout':       0.2,
        'batch_size':    BATCH_SIZE,
        'cnn_channels':  [32, 64, 128],
    }

    TUNING_STAGES = [
        ('learning_rate', [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]),
        ('hidden_size',   [128, 256, 512]),
        ('num_layers',    [1, 2, 3]),
        ('dropout',       [0.1, 0.2, 0.3, 0.4, 0.5]),
        ('weight_decay',  [1e-6, 1e-5, 1e-4, 1e-3]),
    ]

    print('\n[tune] coordinate grid search')
    for param, values in TUNING_STAGES:
        rows = []
        for v in values:
            kw = {**DEFAULTS, param: v}
            _, vl, vr2, _ = fit_eval(
                Xtr, ytr, Xva, yva,
                cnn_channels=kw['cnn_channels'],
                hidden=int(kw['hidden_size']),
                num_layers=int(kw['num_layers']),
                dropout=float(kw['dropout']),
                lr=float(kw['learning_rate']),
                weight_decay=float(kw['weight_decay']),
                batch=int(kw['batch_size']),
                epochs=TUNE_EPOCHS,
            )
            rows.append({param: v, 'val_loss': vl, 'val_r2': vr2})
            print(f'  {param}={v}  val_loss={vl:.4f}  val_r2={vr2:.3f}')
        stage_df = pd.DataFrame(rows)
        stage_df.to_csv(OUT_DIR / f'tuning_cnn_lstm_{param}.csv', index=False)
        best_idx = int(stage_df['val_r2'].idxmax())
        DEFAULTS[param] = values[best_idx]
        print(f'  → best {param} = {DEFAULTS[param]}')

    params = {k: v for k, v in DEFAULTS.items()}
    print(f'\n[best params] {params}')
    with open(OUT_DIR / 'best_params_cnn_lstm.json', 'w') as f:
        json.dump(params, f, indent=2, default=str)
    print(f'[written] best params  -> {OUT_DIR / "best_params_cnn_lstm.json"}')

    # ---- final training (longer) on the 80% train portion only ----
    print('\n[final] training final CNN-LSTM with best params on 80% train portion')
    final_model, val_loss, val_r2, epoch_df = fit_eval(
        Xtr, ytr, Xva, yva,
        cnn_channels=params['cnn_channels'],
        hidden=int(params['hidden_size']),
        num_layers=int(params['num_layers']),
        dropout=float(params['dropout']),
        lr=float(params['learning_rate']),
        weight_decay=float(params['weight_decay']),
        batch=int(params['batch_size']),
        epochs=FINAL_EPOCHS, verbose=True,
    )
    print(f'[final] inner-val_loss={val_loss:.4f}  inner-val_R2={val_r2:.3f}')
    epoch_df.to_csv(OUT_DIR / 'training_epochs_cnn_lstm.csv', index=False)
    print(f'[written] epoch history -> {OUT_DIR / "training_epochs_cnn_lstm.csv"}')

    torch.save({'state_dict': final_model.state_dict(),
                'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_,
                'params': params, 'patch': PATCH, 't_window': T_WINDOW,
                'target': TARGET},
               C.MODEL_DIR / f'cnn_lstm_{TARGET}.pt')

    # ---- helpers: deterministic predict + MC uncertainty ----
    def _predict(Xarr):
        final_model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, Xarr.shape[0], 4096):
                xb = torch.from_numpy(Xarr[i:i + 4096]).to(DEVICE)
                outs.append(final_model(xb).cpu().numpy())
        return np.concatenate(outs)

    def _predict_mc_std(Xarr):
        """Returns per-pixel std of MC Dropout log10 predictions."""
        stds = []
        for i in range(0, Xarr.shape[0], 4096):
            xb = torch.from_numpy(Xarr[i:i + 4096]).to(DEVICE)
            _, std = final_model.predict_mc(xb, n_samples=MC_SAMPLES)
            stds.append(std.cpu().numpy())
        return np.concatenate(stds)

    # ---- train CSV (predictions on the 80% train portion) ----
    train_pred_log = _predict(Xtr_full)
    train_pred_lin = (10 ** train_pred_log).astype(np.float32)
    train_truth_lin = (10 ** ytr_full).astype(np.float32)
    CM.save_pred_csv(OUT_DIR / 'train_pred_cnn_lstm.csv',
                     y_true=train_truth_lin, y_pred=train_pred_lin,
                     lat=lat_tr, lon=lon_tr, year=yr_tr, target=TARGET)

    # ---- test CSV (predictions on the 20% held-out portion of 2019-2023) ----
    test_pred_log = _predict(Xte)
    test_pred_lin = (10 ** test_pred_log).astype(np.float32)
    test_truth_lin = (10 ** yte_log_arr).astype(np.float32)
    CM.save_pred_csv(OUT_DIR / 'test_pred_cnn_lstm.csv',
                     y_true=test_truth_lin, y_pred=test_pred_lin,
                     lat=lat_te, lon=lon_te, year=yr_te, target=TARGET)

    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    yte_log_pred = np.log10(test_pred_lin + EPS)
    holdout_metrics = {
        'rmse_log10':  float(np.sqrt(mean_squared_error(yte_log_arr, yte_log_pred))),
        'mae_log10':   float(mean_absolute_error(yte_log_arr, yte_log_pred)),
        'r2_log10':    float(r2_score(yte_log_arr, yte_log_pred)),
        'rmse':        float(np.sqrt(mean_squared_error(test_truth_lin, test_pred_lin))),
        'mae':         float(mean_absolute_error(test_truth_lin, test_pred_lin)),
        'mean_bias':   float(np.mean(test_pred_lin - test_truth_lin)),
        'pearson_r':   float(np.corrcoef(test_truth_lin, test_pred_lin)[0, 1]),
        'n_pixels':    int(test_truth_lin.size),
        'split':       'holdout_2019_2023',
        'model':       'cnn_lstm', 'anomaly': ANOM,
        'target':      TARGET, 'units': UNITS,
    }

    # ---- 2024 unseen-year inference (gridded) ----
    print('[infer] building 2024 patches...')
    X24, lat_i, lon_i, ds24, yrs_used = build_2024_inputs(target=TARGET)
    print(f'    X24 {X24.shape} (years={yrs_used})')
    X24_s, _ = standardize_patches(X24, scaler=scaler)

    azm = CM.always_zero_mask(C.TRAIN_YEARS, target=TARGET)
    africa = ds24['africa_mask'].values.astype(bool)
    truth  = ds24[CM.target_var(TARGET)].values
    out      = np.full(truth.shape, np.nan, dtype=np.float32)
    out_log  = np.full(truth.shape, np.nan, dtype=np.float32)

    preds_log = _predict(X24_s)
    preds_lin = (10 ** preds_log).astype(np.float32)
    out[lat_i, lon_i]     = preds_lin
    out_log[lat_i, lon_i] = preds_log.astype(np.float32)

    print('[infer] computing MC Dropout uncertainty...')
    preds_std = _predict_mc_std(X24_s)
    out_std = np.full(truth.shape, np.nan, dtype=np.float32)
    out_std[lat_i, lon_i] = preds_std.astype(np.float32)
    if C.SKIP_ZERO_PREDICT:
        zero24 = np.isfinite(truth) & (truth == 0.0)
        out     = np.where(zero24, 0.0, out)
        out_log = np.where(zero24, np.nan, out_log)
    out = np.where(azm, 0.0, out)
    out = np.where(africa, out, np.nan)
    out_log = np.where(africa, out_log, np.nan)
    out_std = np.where(africa, out_std, np.nan)

    # Passthrough: pixels where EDGAR truth < 1 keep the original EDGAR value
    below_threshold = africa & np.isfinite(truth) & (truth < 1.0)
    out     = np.where(below_threshold, truth, out)
    out_log = np.where(below_threshold, np.log10(truth + EPS), out_log)
    out_std = np.where(below_threshold, 0.0, out_std)
    sig_africa = africa & np.isfinite(truth) & (truth >= 1.0)

    sc24 = CM.metrics_grid(out, truth, sig_africa, target=TARGET)
    sc24.update(model='cnn_lstm', anomaly=ANOM, split='unseen_year_2024')
    pd.DataFrame([holdout_metrics, sc24]).to_csv(OUT_DIR / 'metrics_cnn_lstm.csv', index=False)
    print(f'\n[holdout 2019-2023] {holdout_metrics}')
    print(f'[unseen 2024]        {sc24}')

    p = CM.write_prediction_grid(out, ds24, model_name='cnn_lstm', target=TARGET,
                                 pred_log_grid=out_log,
                                 pred_uncertainty_grid=out_std,
                                 uncertainty_description=(
                                     f'MC Dropout std of log10 predictions '
                                     f'(epistemic uncertainty, {MC_SAMPLES} samples)'))
    print(f'[written] {p}')


if __name__ == '__main__':
    main()
