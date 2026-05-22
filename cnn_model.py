"""
CNN CH4-emission model (no LSTM).

Per-pixel sample:
    Input  : tensor of shape (F, P, P)
             F = number of features (config.FEATURES)
             P = patch size (default 9x9 cells, ~0.9° around the pixel)

CNN encoder:
    Conv2d(F  -> 32, 3x3) BN ReLU
    Conv2d(32 -> 64, 3x3) BN ReLU MaxPool(2)
    Conv2d(64 -> 96, 3x3) BN ReLU
    Conv2d(96 -> 128, 3x3) BN ReLU AdaptiveAvgPool(1)
    -> 128-d embedding
MLP head (mlp_depth=1):
    Linear(128 -> H) ReLU Dropout
    Linear(H  -> 1)   -> predicts log10(EDGAR + EPS) for the target year
MLP head (mlp_depth=2):
    Linear(128 -> H) ReLU Dropout
    Linear(H -> H//2) ReLU Dropout
    Linear(H//2 -> 1)

Training tuples:
    for y in TRAIN_YEARS:
        (features(y), pixel) -> EDGAR(y)
2024 inference:
    every Africa pixel of 2024.

Tuning grids:
    1. learning_rate
    2. mlp_hidden
    3. dropout
    4. mlp_depth
    5. weight_decay

Outputs (in OUTPUT_DIR/cnn/<TARGET>/):
    tuning_cnn_<param>.csv
    best_params_cnn.json
    metrics_cnn.csv
    train_pred_cnn.csv
    test_pred_cnn.csv
    predictions_2024_cnn_<TARGET>.nc
    MODEL_DIR/cnn_<TARGET>.pt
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

OUT_DIR = C.OUTPUT_DIR / 'cnn' / C.TARGET
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANOM   = 'ch4_anom_domain'
TARGET = C.TARGET
EPS    = CM.eps_for(TARGET)
UNITS  = CM.target_units(TARGET)

# ---------------- Settings ----------------
PATCH        = 9            # 9x9 cells
SUBSAMPLE    = 1.0          # fraction of training pixels per year
BATCH_SIZE   = 1024
TUNE_EPOCHS  = 25
FINAL_EPOCHS = 100
MC_SAMPLES   = 50           # Monte Carlo Dropout forward passes for uncertainty
NUM_FEATS    = len(C.FEATURES)


# ---------------------------------------------------------------------------
def build_year_stack(year, anom=ANOM):
    """(F, NY, NX) feature stack for `year`; per-feature NaN -> finite median."""
    ds = CM.load_year(year)
    X = CM.feature_stack(ds, anom)              # (NY, NX, F)
    arr = np.transpose(X, (2, 0, 1)).astype(np.float32)
    for f in range(arr.shape[0]):
        a = arr[f]
        if np.isnan(a).any():
            med = np.nanmedian(a)
            if not np.isfinite(med):
                med = 0.0
            arr[f] = np.where(np.isfinite(a), a, med).astype(np.float32)
    return arr


def extract_patches(stack_fhw: np.ndarray, lat_idx, lon_idx, p=PATCH):
    """stack_fhw: (F, NY, NX); returns (N, F, P, P) with reflect padding."""
    half = p // 2
    F, NY, NX = stack_fhw.shape
    pad = np.pad(stack_fhw, ((0, 0), (half, half), (half, half)), mode='reflect')
    N = lat_idx.shape[0]
    out = np.empty((N, F, p, p), dtype=np.float32)
    for k in range(N):
        i, j = lat_idx[k], lon_idx[k]
        out[k] = pad[:, i:i + p, j:j + p]
    return out


def build_training_set(train_years, patch=PATCH, subsample=SUBSAMPLE,
                       anom=ANOM, rng_seed=0, target=None):
    """Build (X, y, lat, lon, year) for each train year."""
    target = target or TARGET
    tvar   = CM.target_var(target)
    skip_zero  = C.SKIP_ZERO_TRAIN
    min_target = C.MIN_TARGET.get(target, 0.0)
    rng = np.random.default_rng(rng_seed)
    print(f'[train years] {list(train_years)}  skip_zero={skip_zero}  min_target={min_target}')

    Xs, ys, lats, lons, yrs = [], [], [], [], []
    for y in train_years:
        ds = CM.load_year(y)
        africa = ds['africa_mask'].values.astype(bool)
        targ_grid = ds[tvar].values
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
        lat_v = ds['lat'].values[lat_i]
        lon_v = ds['lon'].values[lon_i]
        targ  = targ_grid[lat_i, lon_i]

        stack = build_year_stack(y, anom)
        patches = extract_patches(stack, lat_i, lon_i, patch)
        Xs.append(patches); ys.append(targ); lats.append(lat_v); lons.append(lon_v)
        yrs.append(np.full(targ.shape[0], y, dtype=np.int32))
        print(f'  year={y}  samples={patches.shape[0]}')

    X = np.concatenate(Xs); Y = np.concatenate(ys)
    lat = np.concatenate(lats); lon = np.concatenate(lons); yr = np.concatenate(yrs)
    return X, Y, lat, lon, yr


def build_2024_inputs(patch=PATCH, anom=ANOM, target=None):
    """Patches over every Africa pixel of 2024 for inference."""
    target = target or TARGET
    tvar   = CM.target_var(target)
    ds24 = CM.load_year(2024)
    africa = ds24['africa_mask'].values.astype(bool)
    targ_grid = ds24[tvar].values
    m = africa & np.isfinite(targ_grid)
    idx = np.argwhere(m)
    lat_i, lon_i = idx[:, 0], idx[:, 1]
    stack = build_year_stack(2024, anom)
    patches = extract_patches(stack, lat_i, lon_i, patch)
    return patches, lat_i, lon_i, ds24


# ---------------------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self, in_feats=NUM_FEATS, mlp_hidden=128, dropout=0.2, mlp_depth=1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_feats, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),       nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1),       nn.BatchNorm2d(96),  nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, 3, padding=1),      nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, 3, padding=1),     nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.emb_dim = 192
        if mlp_depth == 2:
            self.head = nn.Sequential(
                nn.Linear(self.emb_dim, mlp_hidden), nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, mlp_hidden // 2), nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden // 2, 1),
            )
        else:  # mlp_depth == 1
            self.head = nn.Sequential(
                nn.Linear(self.emb_dim, mlp_hidden), nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, 1),
            )

    def forward(self, x):                       # x: (N, F, P, P)
        z = self.cnn(x).flatten(1)              # (N, 192)
        return self.head(z).squeeze(-1)

    def predict_mc(self, x, n_samples=MC_SAMPLES):
        """MC Dropout inference: BN in eval mode, Dropout active.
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
    """Per-feature standardisation across N*P*P; returns scaled X and scaler."""
    N, F, P1, P2 = X.shape
    flat = X.transpose(0, 2, 3, 1).reshape(-1, F)        # (N*P*P, F)
    if scaler is None:
        scaler = StandardScaler().fit(flat)
    flat = scaler.transform(flat).astype(np.float32)
    Xs = flat.reshape(N, P1, P2, F).transpose(0, 3, 1, 2)
    return Xs, scaler


def fit_eval(X_tr, y_tr, X_va, y_va, *, mlp_hidden, dropout, lr, weight_decay,
             mlp_depth=1, epochs=TUNE_EPOCHS, batch=BATCH_SIZE, verbose=False):
    model = CNN(NUM_FEATS, mlp_hidden=mlp_hidden, dropout=dropout, mlp_depth=mlp_depth).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 1e-2)
    loss_fn = nn.MSELoss()

    tr_dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                       batch_size=batch, shuffle=True, drop_last=False)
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
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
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


# ---------------- Hyperparameter tuning grids ----------------
# Ranges extended for learning_rate, mlp_hidden, dropout — previous best was at
# the upper boundary in each case (3e-3, 256, 0.4 respectively).
TUNING_STAGES = [
    ('learning_rate', [1e-3, 3e-3, 5e-3, 7e-3, 1e-2]),
    ('mlp_hidden',    [128, 256, 512, 1024]),
    ('dropout',       [0.3, 0.4, 0.5, 0.6]),
    ('mlp_depth',     [1, 2]),
    ('weight_decay',  [0.0, 1e-5, 1e-4]),
]

DEFAULTS = dict(learning_rate=3e-3, mlp_hidden=256, dropout=0.4, mlp_depth=1, weight_decay=0.0)


def main():
    print(f'[anomaly] {ANOM}  patch={PATCH}  subsample={SUBSAMPLE}')
    print(f'[target]  {TARGET}  ({UNITS})  EPS={EPS}')

    # ---- build dataset ----
    X, y, lat, lon, yr = build_training_set(C.TRAIN_YEARS, target=TARGET)
    print(f'[data] X {X.shape}  y {y.shape}')

    # standardise (fit on full set; reused for inference)
    X_s, scaler = standardize_patches(X)
    y_log = np.log10(y + EPS).astype(np.float32)

    # train/test split *within* TRAIN_YEARS (stratified by year)
    (Xtr_full, ytr_full, lat_tr, lon_tr, yr_tr,
     Xte,      yte_log_arr, lat_te, lon_te, yr_te) = _split_train_test_by_year(
        X_s, y_log, lat, lon, yr, test_frac=0.20, seed=0)
    print(f'[split] train {Xtr_full.shape}  test {Xte.shape}  '
          f'(per-year test counts: { {int(yv): int((yr_te==yv).sum()) for yv in np.unique(yr_te)} })')

    # carve a small inner-val for tuning + early stopping (15% of train)
    Xtr, ytr, Xva, yva = _split_train_val(Xtr_full, ytr_full, val_frac=0.15, seed=1)
    print(f'[tune-split] inner train {Xtr.shape}  inner val {Xva.shape}')

    params = dict(DEFAULTS)
    for name, values in TUNING_STAGES:
        rows = []
        print(f'\n--- tuning {name} :: grid={values} ---')
        for v in values:
            trial = dict(params); trial[name] = v
            print(f'    trying {name}={v}  (others={ {k: trial[k] for k in DEFAULTS} })')
            _, vl, vr2, _ = fit_eval(Xtr, ytr, Xva, yva,
                                     mlp_hidden=int(trial['mlp_hidden']),
                                     dropout=float(trial['dropout']),
                                     lr=float(trial['learning_rate']),
                                     weight_decay=float(trial['weight_decay']),
                                     mlp_depth=int(trial['mlp_depth']),
                                     epochs=TUNE_EPOCHS)
            rows.append({name: v, 'val_loss': vl, 'val_r2': vr2})
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / f'tuning_cnn_{name}.csv', index=False)
        best = df.sort_values('val_loss').iloc[0]
        params[name] = best[name]
        if name in ('mlp_hidden', 'mlp_depth'):
            params[name] = int(params[name])
        print(f'    -> best {name} = {params[name]}  (val_loss={best.val_loss:.4f}, R2={best.val_r2:.3f})')

    with open(OUT_DIR / 'best_params_cnn.json', 'w') as f:
        json.dump(params, f, indent=2, default=float)
    print(f'\n[best params] {params}')

    # ---- final training (longer) on the 80% train portion only ----
    print('\n[final] training final CNN with best params on 80% train portion')
    final_model, val_loss, val_r2, epoch_df = fit_eval(
        Xtr, ytr, Xva, yva,
        mlp_hidden=int(params['mlp_hidden']),
        dropout=float(params['dropout']),
        lr=float(params['learning_rate']),
        weight_decay=float(params['weight_decay']),
        mlp_depth=int(params['mlp_depth']),
        epochs=FINAL_EPOCHS, verbose=True,
    )
    print(f'[final] inner-val_loss={val_loss:.4f}  inner-val_R2={val_r2:.3f}')
    epoch_df.to_csv(OUT_DIR / 'training_epochs_cnn.csv', index=False)
    print(f'[written] epoch history -> {OUT_DIR / "training_epochs_cnn.csv"}')

    torch.save({'state_dict': final_model.state_dict(),
                'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_,
                'params': params, 'patch': PATCH,
                'target': TARGET},
               C.MODEL_DIR / f'cnn_{TARGET}.pt')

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
    CM.save_pred_csv(OUT_DIR / 'train_pred_cnn.csv',
                     y_true=train_truth_lin, y_pred=train_pred_lin,
                     lat=lat_tr, lon=lon_tr, year=yr_tr, target=TARGET)

    # ---- test CSV (predictions on the 20% held-out portion of TRAIN_YEARS) ----
    test_pred_log = _predict(Xte)
    test_pred_lin = (10 ** test_pred_log).astype(np.float32)
    test_truth_lin = (10 ** yte_log_arr).astype(np.float32)
    CM.save_pred_csv(OUT_DIR / 'test_pred_cnn.csv',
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
        'split':       'holdout_train_years',
        'model':       'cnn', 'anomaly': ANOM,
        'target':      TARGET, 'units': UNITS,
    }

    # ---- 2024 unseen-year inference (gridded) ----
    print('[infer] building 2024 patches...')
    X24, lat_i, lon_i, ds24 = build_2024_inputs(target=TARGET)
    print(f'    X24 {X24.shape}')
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

    # Passthrough: for pixels where truth < 1, replace model prediction with
    # the original EDGAR value so the output map is complete.
    below_threshold = africa & np.isfinite(truth) & (truth < 1.0)
    out     = np.where(below_threshold, truth, out)
    out_log = np.where(below_threshold, np.log10(truth + EPS), out_log)
    # Uncertainty is set to 0 for passthrough pixels (no model used)
    out_std = np.where(below_threshold, 0.0, out_std)

    # Metrics only on pixels used in training (truth >= 1)
    sig_africa = africa & np.isfinite(truth) & (truth >= 1.0)
    sc24 = CM.metrics_grid(out, truth, sig_africa, target=TARGET)
    sc24.update(model='cnn', anomaly=ANOM, split='unseen_year_2024')
    pd.DataFrame([holdout_metrics, sc24]).to_csv(OUT_DIR / 'metrics_cnn.csv', index=False)
    print(f'\n[holdout train years] {holdout_metrics}')
    print(f'[unseen 2024]         {sc24}')

    p = CM.write_prediction_grid(out, ds24, model_name='cnn', target=TARGET,
                                 pred_log_grid=out_log,
                                 pred_uncertainty_grid=out_std)
    print(f'[written] {p}')


if __name__ == '__main__':
    main()
