"""
XGBoost CH4-emission model with sequential hyperparameter tuning over Africa.

Stages (carry forward best param after each stage):
    1. n_estimators
    2. max_depth
    3. min_child_weight
    4. gamma
    5. subsample / colsample_bytree
    6. reg_alpha / reg_lambda
    7. learning_rate

Outputs (in OUTPUT_DIR/xgboost/):
    tuning_xgboost_<param>.csv      one row per grid value
    best_params_xgboost.json
    metrics_xgboost.csv
    train_pred_xgboost.csv          (y_true, y_pred, lat, lon, year)
    test_pred_xgboost.csv           (y_true, y_pred, lat, lon, year=2024)
    predictions_2024_xgboost.nc     (gridded)
    MODEL_DIR/xgboost.pkl
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import GridSearchCV

import config as C
import common as CM

# ---------------------------------------------------------------------------
# Target ('emissions' or 'flux'); set via env var CH4_TARGET (see config.py)
TARGET = C.TARGET
EPS    = CM.eps_for(TARGET)
UNITS  = CM.target_units(TARGET)

OUT_DIR = C.OUTPUT_DIR / 'xgboost' / TARGET
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANOM = 'ch4_anom_domain'

# ---------------- Tuning configuration ---------------- #
# These mirror the user-provided grid plan; CV=2 keeps cost manageable.
TUNING_STAGES = [
    ('n_estimators',      [200, 400, 600, 800, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000]),
    ('max_depth',         [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
    ('min_child_weight',  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ('gamma',             [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]),
    ('subsample',         [0.6, 0.7, 0.8, 0.9, 1.0]),
    ('colsample_bytree',  [0.6, 0.7, 0.8, 0.9, 1.0]),
    ('reg_alpha',         [0, 0.001, 0.01, 0.1, 1.0]),
    ('reg_lambda',        [1.0, 1.5, 2.0, 3.0, 5.0]),
    ('learning_rate',     [0.01, 0.03, 0.05, 0.1, 0.2]),
]

BASE_PARAMS = {
    'learning_rate':     0.1,
    'n_estimators':      600,
    'max_depth':         6,
    'min_child_weight':  1,
    'gamma':             0,
    'subsample':         0.8,
    'colsample_bytree':  0.8,
    'reg_alpha':         0,
    'reg_lambda':        1.0,
    'tree_method':       'hist',
    'objective':         'reg:squarederror',
    'random_state':      0,
    'n_jobs':            1,        # let GridSearchCV parallelise
}

GRID_N_JOBS = 16   # parallel CV fits
CV_FOLDS    = 2
SCORING     = 'r2'
QUANTILE_ALPHA = [0.1, 0.9]   # for prediction interval uncertainty


# ---------------------------------------------------------------------------
def _tune_stage(name: str, values, params: dict, X, y) -> tuple[dict, pd.DataFrame]:
    """Tune a single hyperparameter; return updated params dict and per-value scores."""
    print(f'\n--- tuning {name} :: grid={values} ---')
    model = xgb.XGBRegressor(**params)
    gs = GridSearchCV(estimator=model, param_grid={name: values},
                      scoring=SCORING, cv=CV_FOLDS, verbose=1, n_jobs=GRID_N_JOBS)
    gs.fit(X, y)
    cv = gs.cv_results_
    df = pd.DataFrame({
        name: values,
        'mean_test_score': cv['mean_test_score'],
        'std_test_score':  cv['std_test_score'],
        'mean_fit_time':   cv['mean_fit_time'],
    })
    out_csv = OUT_DIR / f'tuning_xgboost_{name}.csv'
    df.to_csv(out_csv, index=False)
    print(f'    saved {out_csv}')
    print(f'    best {name} = {gs.best_params_[name]}  (R2={gs.best_score_:.4f})')

    new_params = dict(params)
    new_params[name] = gs.best_params_[name]
    return new_params, df


def main():
    print(f'[device] CPU; n_jobs(GridSearchCV)={GRID_N_JOBS}, CV={CV_FOLDS}')
    print(f'[anomaly] using {ANOM}')
    print(f'[target]  {TARGET}  ({UNITS})  EPS={EPS}')

    # ---------------- Data ----------------
    train_years = C.TRAIN_YEARS                                          # 2019-2023
    print('[load] training samples (drop target<=0)...')
    X_all, y_all, lat_all, lon_all, yr_all = CM.assemble(
        train_years, ANOM, drop_zero=True, return_coords=True, target=TARGET)
    print(f'    full set: X {X_all.shape}  y {y_all.shape}')

    # Train/test split *within* 2019-2023 (stratified by year)
    Xtr, ytr, lat_tr, lon_tr, yr_tr, Xte, yte, lat_te, lon_te, yr_te = \
        CM.train_test_split_by_year(X_all, y_all, lat_all, lon_all, yr_all,
                                    test_frac=0.20, seed=0)
    ytr_log = np.log10(ytr + EPS)
    yte_log = np.log10(yte + EPS)
    print(f'    train {Xtr.shape}  test {Xte.shape}  '
          f'(per-year test counts: '
          f'{ {int(y): int((yr_te==y).sum()) for y in np.unique(yr_te)} })')

    # ---------------- Sequential tuning (on train portion only) ----------------
    params = dict(BASE_PARAMS)
    for name, values in TUNING_STAGES:
        params, _ = _tune_stage(name, values, params, Xtr, ytr_log)

    with open(OUT_DIR / 'best_params_xgboost.json', 'w') as f:
        json.dump(params, f, indent=2)
    print(f'\n[best params] {params}')

    # ---------------- Final fit on train portion ----------------
    print('\n[final] fitting XGBoost on the training subset with best params')
    final_params = dict(params)
    final_params['n_jobs'] = -1
    final = xgb.XGBRegressor(**final_params)
    final.fit(Xtr, ytr_log)
    joblib.dump(final, C.MODEL_DIR / f'xgboost_{TARGET}.pkl')

    # ---- Quantile models (q=0.1, q=0.9) for uncertainty estimation ----
    print('\n[quantile] fitting q=0.1 and q=0.9 models for prediction interval...')
    q_params = {k: v for k, v in final_params.items() if k != 'objective'}
    q_params['objective'] = 'reg:quantileerror'

    q10_model = xgb.XGBRegressor(**q_params, quantile_alpha=0.1)
    q10_model.fit(Xtr, ytr_log)
    print('    q=0.1 done')

    q90_model = xgb.XGBRegressor(**q_params, quantile_alpha=0.9)
    q90_model.fit(Xtr, ytr_log)
    print('    q=0.9 done')

    joblib.dump(q10_model, C.MODEL_DIR / f'xgboost_{TARGET}_q10.pkl')
    joblib.dump(q90_model, C.MODEL_DIR / f'xgboost_{TARGET}_q90.pkl')

    # ---------------- Train / test predictions (within 2019-2023) ----------------
    train_pred_lin = (10 ** final.predict(Xtr)).astype(np.float32)
    test_pred_lin  = (10 ** final.predict(Xte)).astype(np.float32)

    CM.save_pred_csv(OUT_DIR / 'train_pred_xgboost.csv',
                     y_true=ytr, y_pred=train_pred_lin,
                     lat=lat_tr, lon=lon_tr, year=yr_tr, target=TARGET)
    CM.save_pred_csv(OUT_DIR / 'test_pred_xgboost.csv',
                     y_true=yte, y_pred=test_pred_lin,
                     lat=lat_te, lon=lon_te, year=yr_te, target=TARGET)

    # Held-out (within-train) metrics, both linear and log10 spaces
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    yte_log_pred = np.log10(test_pred_lin + EPS)
    holdout_metrics = {
        'rmse_log10':  float(np.sqrt(mean_squared_error(yte_log, yte_log_pred))),
        'mae_log10':   float(mean_absolute_error(yte_log, yte_log_pred)),
        'r2_log10':    float(r2_score(yte_log, yte_log_pred)),
        'rmse':        float(np.sqrt(mean_squared_error(yte, test_pred_lin))),
        'mae':         float(mean_absolute_error(yte, test_pred_lin)),
        'mean_bias':   float(np.mean(test_pred_lin - yte)),
        'pearson_r':   float(np.corrcoef(yte, test_pred_lin)[0, 1]),
        'n_pixels':    int(yte.size),
        'split':       'holdout_2019_2023',
        'model':       'xgboost', 'anomaly': ANOM,
        'target':      TARGET, 'units': UNITS,
    }

    # ---------------- 2024 unseen-year prediction (gridded) ----------------
    azm = CM.always_zero_mask(C.TRAIN_YEARS, target=TARGET)
    pred_grid, pred_log_grid, ds24 = CM.predict_grid_for_2024(final, ANOM, azm_mask=azm, target=TARGET)
    africa = ds24['africa_mask'].values.astype(bool)
    truth  = ds24[CM.target_var(TARGET)].values

    # Quantile grids for uncertainty
    print('[infer] computing quantile prediction interval for uncertainty...')
    _, q10_log_grid, _ = CM.predict_grid_for_2024(q10_model, ANOM, azm_mask=azm, target=TARGET)
    _, q90_log_grid, _ = CM.predict_grid_for_2024(q90_model, ANOM, azm_mask=azm, target=TARGET)

    # Passthrough: pixels where EDGAR truth < 1 keep the original EDGAR value
    below_threshold = africa & np.isfinite(truth) & (truth < 1.0)
    pred_grid     = np.where(below_threshold, truth, pred_grid)
    pred_log_grid = np.where(below_threshold, np.log10(truth + EPS), pred_log_grid)
    # Passthrough pixels have zero uncertainty (no model used)
    q10_log_grid  = np.where(below_threshold, np.log10(truth + EPS), q10_log_grid)
    q90_log_grid  = np.where(below_threshold, np.log10(truth + EPS), q90_log_grid)

    # Uncertainty = 80% prediction interval width in log10 space
    uncertainty_grid = np.where(africa, q90_log_grid - q10_log_grid, np.nan).astype(np.float32)
    uncertainty_grid = np.where(below_threshold, 0.0, uncertainty_grid)
    sig_africa = africa & np.isfinite(truth) & (truth >= 1.0)
    sc24 = CM.metrics_grid(pred_grid, truth, sig_africa, target=TARGET)
    sc24.update(model='xgboost', anomaly=ANOM, split='unseen_year_2024')

    pd.DataFrame([holdout_metrics, sc24]).to_csv(OUT_DIR / 'metrics_xgboost.csv', index=False)
    print(f'\n[holdout 2019-2023] {holdout_metrics}')
    print(f'[unseen 2024]        {sc24}')

    p = CM.write_prediction_grid(pred_grid, ds24, model_name='xgboost', target=TARGET,
                                 pred_log_grid=pred_log_grid,
                                 pred_uncertainty_grid=uncertainty_grid,
                                 uncertainty_description=(
                                     'Quantile prediction interval width: q90 - q10 '
                                     '(80% PI, log10 units)')
                                 )
    print(f'[written] {p}')


if __name__ == '__main__':
    main()
