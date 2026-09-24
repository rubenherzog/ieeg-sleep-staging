#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smoke tests for the staging pipeline, using synthetic data - no real EEG
recordings required. These do not validate the science; they only check
that the migrated functions run without errors and return outputs of the
expected shape/range, so a broken import or a typo introduced during the
migration from the original repo would be caught here.

Run with: pytest tests/ (or: python -m pytest tests/)
"""
import numpy as np

from staging.single_night import loo_xgboost_multiclass_par
from staging.cross_night_simple import cross_night_prediction
from staging.metrics import flatten_metrics


SLEEP_STAGES = ["W", "N1", "N2", "N3", "R"]
STAGE_MAPPING = {label: idx for idx, label in enumerate(SLEEP_STAGES)}


def _synthetic_features(n_epochs=60, n_features=308, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_epochs, n_features))
    y = rng.integers(0, len(SLEEP_STAGES), size=n_epochs)
    return x, y


def test_loo_xgboost_multiclass_par_smoke():
    x, y = _synthetic_features(n_epochs=30, n_features=20)  # small n for speed
    acc, kappa, cm, y_probas, loo_y_pred = loo_xgboost_multiclass_par(x, y, ncpus=1)

    assert 0.0 <= acc <= 1.0
    assert -1.0 <= kappa <= 1.0
    assert cm.shape == (len(np.unique(y)), len(np.unique(y)))
    assert len(loo_y_pred) == len(y)


def test_cross_night_prediction_smoke():
    n_nights = 3
    this_feats = []
    this_hypnos = []
    for i in range(n_nights):
        x, y_int = _synthetic_features(n_epochs=25, n_features=15, seed=i)
        this_feats.append(x.T)  # cross_night_prediction expects (n_features, n_epochs)
        this_hypnos.append(np.array([SLEEP_STAGES[c] for c in y_int]))

    params = {
        'objective': 'multi:softprob',
        'num_class': len(SLEEP_STAGES),
        'eval_metric': 'mlogloss',
        'learning_rate': 0.1,
        'max_depth': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'n_jobs': 1,
    }

    acc, kappa, cms = cross_night_prediction(this_hypnos, this_feats, params, STAGE_MAPPING)

    assert acc.shape == (n_nights,)
    assert kappa.shape == (n_nights,)
    assert cms.shape == (len(SLEEP_STAGES), len(SLEEP_STAGES), n_nights)
    assert np.all((acc >= 0.0) & (acc <= 1.0))


def test_flatten_metrics():
    cm_diag = np.array([0.8, 0.7, 0.9, 0.6, 0.5])
    norm_freq = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    flat = flatten_metrics(cm_diag, norm_freq)

    assert len(flat) == 10
    assert flat[:5] == cm_diag.tolist()
    assert flat[5:] == norm_freq.tolist()
