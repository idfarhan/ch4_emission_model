"""
Random Forest CH4-emission model with sequential hyperparameter tuning.

Stages (carry forward best after each):
    1. n_estimators
    2. max_depth
    3. min_samples_leaf
    4. min_samples_split
    5. max_features

Outputs (in OUTPUT_DIR/random_forest/):
    tuning_random_forest_<param>.csv
    best_params_random_forest.json
    metrics_random_forest.csv
    train_pred_random_forest.csv
    test_pred_random_forest.csv
    predictions_2024_random_forest.nc
    MODEL_DIR/random_forest.pkl
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

import config as C
import common as CM

# Target ('emissions' or 'flux'); set via env var CH4_TARGET (see config.py)
TARGET = C.TARGET
EPS    = CM.eps_for(TARGET)
UNITS  = CM.target_units(TARGET)

OUT_DIR = C.OUTPUT_DIR / 'random_forest' / TARGET
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANOM = 'ch4_anom_domain'

TUNING_STAGES = [
    ('n_estimators',      [100, 200, 300, 500, 700, 1000]),
    ('max_depth',         [None, 10, 15, 20, 25, 30, 40]),
    ('min_samples_leaf',  [1, 2, 3, 5, 8, 12, 20]),
    ('min_samples_split', [2, 4, 6, 10, 20]),
    ('max_features',      ['sqrt', 'log2', 0.5, 0.75, 1.0]),
]

BASE_PARAMS = {
    'n_estimators':      300,
    'max_depth':         20,
    'min_samples_leaf':  5,
    'min_samples_split': 2,
    'max_features':      'sqrt',
    'random_state':      0,
    'n_jobs':            1,                # forest-internal threads (kept low for GS parallelism)
}

GRID_N_JOBS = 12
CV_FOLDS    = 2
SCORING     = 'r2'


def _tune_stage(name, values, params, X, y):
    print(f'\n--- tuning {name} :: grid={values} ---')
    base = dict(params)
    base.pop('n_jobs', None)               # keep tree-level n_jobs as in BASE_PARAMS
    model = RandomForestRegressor(**params)
    gs = GridSearchCV(estimator=model, param_grid={name: values},
                      scoring=SCORING, cv=CV_FOLDS, verbose=1, n_jobs=GRID_N_JOBS)
    gs.fit(X, y)
    cv = gs.cv_results_
    df = pd.DataFrame({
        name: [str(v) for v in values],
        'mean_test_score': cv['mean_test_score'],
        'std_test_score':  cv['std_test_score'],
        'mean_fit_time':   cv['mean_fit_time'],
    })
    df.to_csv(OUT_DIR / f'tuning_random_forest_{name}.csv', index=False)
    print(f'    best {name} = {gs.best_params_[name]}  (R2={gs.best_score_:.4f})')

    new_params = dict(params)
    new_params[name] = gs.best_params_[name]
    return new_params


def main():
    print(f'[device] CPU; GS n_jobs={GRID_N_JOBS}, CV={CV_FOLDS}')
    print(f'[anomaly] using {ANOM}')
    print(f'[target]  {TARGET}  ({UNITS})  EPS={EPS}')

    train_years = C.TRAIN_YEARS
    X_all, y_all, lat_all, lon_all, yr_all = CM.assemble(
        train_years, ANOM, drop_zero=True, return_coords=True, target=TARGET)
    print(f'    full set: X {X_all.shape}  y {y_all.shape}')

    Xtr, ytr, lat_tr, lon_tr, yr_tr, Xte, yte, lat_te, lon_te, yr_te = \
        CM.train_test_split_by_year(X_all, y_all, lat_all, lon_all, yr_all,
                                    test_frac=0.20, seed=0)
    ytr_log = np.log10(ytr + EPS)
    yte_log = np.log10(yte + EPS)
    print(f'    train {Xtr.shape}  test {Xte.shape}')

    params = dict(BASE_PARAMS)
    for name, values in TUNING_STAGES:
        params = _tune_stage(name, values, params, Xtr, ytr_log)

    with open(OUT_DIR / 'best_params_random_forest.json', 'w') as f:
        json.dump({k: (v if not callable(v) else str(v)) for k, v in params.items()}, f, indent=2)
    print(f'\n[best params] {params}')

    print('\n[final] fitting RF on the training subset with best params')
    final_params = dict(params)
    final_params['n_jobs'] = -1
    final = RandomForestRegressor(**final_params)
    final.fit(Xtr, ytr_log)
    joblib.dump(final, C.MODEL_DIR / f'random_forest_{TARGET}.pkl')

    train_pred_lin = (10 ** final.predict(Xtr)).astype(np.float32)
    test_pred_lin  = (10 ** final.predict(Xte)).astype(np.float32)

    CM.save_pred_csv(OUT_DIR / 'train_pred_random_forest.csv',
                     y_true=ytr, y_pred=train_pred_lin,
                     lat=lat_tr, lon=lon_tr, year=yr_tr, target=TARGET)
    CM.save_pred_csv(OUT_DIR / 'test_pred_random_forest.csv',
                     y_true=yte, y_pred=test_pred_lin,
                     lat=lat_te, lon=lon_te, year=yr_te, target=TARGET)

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
        'model':       'random_forest', 'anomaly': ANOM,
        'target':      TARGET, 'units': UNITS,
    }

    azm = CM.always_zero_mask(C.TRAIN_YEARS, target=TARGET)
    pred_grid, pred_log_grid, ds24 = CM.predict_grid_for_2024(final, ANOM, azm_mask=azm, target=TARGET)
    africa = ds24['africa_mask'].values.astype(bool)
    truth  = ds24[CM.target_var(TARGET)].values
    # Passthrough: pixels where EDGAR truth < 1 keep the original EDGAR value
    below_threshold = africa & np.isfinite(truth) & (truth < 1.0)
    pred_grid     = np.where(below_threshold, truth, pred_grid)
    pred_log_grid = np.where(below_threshold, np.log10(truth + EPS), pred_log_grid)
    sig_africa = africa & np.isfinite(truth) & (truth >= 1.0)
    sc24 = CM.metrics_grid(pred_grid, truth, sig_africa, target=TARGET)
    sc24.update(model='random_forest', anomaly=ANOM, split='unseen_year_2024')

    pd.DataFrame([holdout_metrics, sc24]).to_csv(OUT_DIR / 'metrics_random_forest.csv', index=False)
    print(f'\n[holdout 2019-2023] {holdout_metrics}')
    print(f'[unseen 2024]        {sc24}')

    # ── Tree-variance uncertainty (analogous to MC Dropout) ──────────────────
    # Compute the sample std of per-tree log10 predictions across the 2024 grid.
    # Uses Welford's online algorithm → O(n_pixels) memory regardless of n_trees.
    print('\n[uncertainty] computing per-tree prediction std across 2024 grid...')
    X24_unc, y24_unc, m24_unc = CM.stack_features(ds24, ANOM, target=TARGET)
    if C.SKIP_ZERO_PREDICT:
        m24_unc = m24_unc & (y24_unc != 0.0)
    X24_valid    = X24_unc[m24_unc]
    n_valid_unc  = int(m24_unc.sum())
    n_trees      = len(final.estimators_)

    running_mean = np.zeros(n_valid_unc, dtype=np.float64)
    running_M2   = np.zeros(n_valid_unc, dtype=np.float64)
    for i, tree in enumerate(final.estimators_):
        preds   = tree.predict(X24_valid).astype(np.float64)   # log10 space
        delta   = preds - running_mean
        running_mean += delta / (i + 1)
        delta2  = preds - running_mean
        running_M2  += delta * delta2
    tree_log_std = np.sqrt(running_M2 / (n_trees - 1)).astype(np.float32)

    shape2d = ds24[CM.target_var(TARGET)].shape
    std_flat = np.full(X24_unc.shape[0], np.nan, dtype=np.float32)
    std_flat[m24_unc] = tree_log_std
    std_grid = std_flat.reshape(shape2d)
    print(f'    n_trees={n_trees}  n_pixels={n_valid_unc}'
          f'  median_std={np.nanmedian(std_grid):.4f} log10')

    p = CM.write_prediction_grid(pred_grid, ds24, model_name='random_forest', target=TARGET,
                                 pred_log_grid=pred_log_grid,
                                 pred_uncertainty_grid=std_grid,
                                 uncertainty_description='Tree-ensemble std (log10 units): '
                                                         'sample std of per-tree log10 predictions')
    print(f'[written] {p}')


if __name__ == '__main__':
    main()
