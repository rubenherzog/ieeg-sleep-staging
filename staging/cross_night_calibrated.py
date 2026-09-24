#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-night sleep staging (calibrated variant): combines all nights of a
subject with night-grouped stratified cross-validation, runs Bayesian
hyperparameter search, and calibrates the final model on a held-out split
(isotonic calibration via CalibratedClassifierCV + FrozenEstimator).

Migrated from Anthony_files/WF_wake_prob_v2.ipynb. This is a more advanced
alternative to staging/cross_night_simple.py: instead of training on a
single night and testing on the rest, it pools all nights together with
StratifiedGroupKFold (grouped by night, so no night leaks across train/test
within a fold) and calibrates the final model's probabilities.

Only mechanical change from the original notebook: `stage_mapping` is an
explicit parameter everywhere instead of a module-level global (some of the
original functions read a `global stage_mapping`, others already took it as
a parameter - this file is consistent throughout).

`optimize_and_calibrate_night` (+ its helpers split_data_by_night and
create_cv_folds) is the version actually used in production in the original
notebook's training loop. `optimize_hyperparameters_stratified_night` and
`optimize_hyperparameters_stratified_night_calibrated` are earlier,
less-modular iterations kept here as-is for reference - `optimize_and_calibrate_night`
supersedes both.
"""
import warnings

import numpy as np
import xgboost as xgb
from skopt import BayesSearchCV
from sklearn.calibration import CalibratedClassifierCV, FrozenEstimator
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight


def create_night_stratified_folds(this_feats, this_hypnos, n_splits=3, shuffle=True, random_state=None):
    """
    Creates stratified folds across multiple nights, ensuring that each fold
    has a similar class distribution *within each night*. The i-th global
    fold consists of combining the i-th local fold from each night.

    Parameters
    ----------
    this_feats : list of np.ndarray
        list of feature matrices per night, each (n_features x n_epochs_in_that_night)
    this_hypnos : list of np.ndarray
        list of label arrays per night, each of length n_epochs_in_that_night
    n_splits : int
        number of folds to create for each night
    shuffle : bool
        whether to shuffle each night's data before splitting
    random_state : int or None
        random seed for reproducibility

    Returns
    -------
    folds : list of (train_indices, test_indices)
    X_all : np.ndarray
        concatenated feature matrix, shape (total_samples, n_features)
    y_all : np.ndarray
        concatenated label array, shape (total_samples,)
    """
    X_list = [f.T for f in this_feats]  # Make each shape (n_epochs_i, n_features)
    y_list = [y for y in this_hypnos]

    X_all = np.vstack(X_list)
    y_all = np.hstack(y_list)

    lengths = [len(arr) for arr in y_list]

    folds_for_night = [[] for _ in range(len(this_feats))]

    offset = 0
    for i, length in enumerate(lengths):
        night_indices = np.arange(offset, offset + length)
        offset += length

        y_night = y_all[night_indices]

        skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        local_folds = list(skf.split(night_indices, y_night))

        for (local_train, local_test) in local_folds:
            train_global = night_indices[local_train]
            test_global = night_indices[local_test]
            folds_for_night[i].append((train_global, test_global))

    folds = []
    for fold_i in range(n_splits):
        train_idx_fold = []
        test_idx_fold = []
        for night_i in range(len(this_feats)):
            (train_local, test_local) = folds_for_night[night_i][fold_i]
            train_idx_fold.extend(train_local)
            test_idx_fold.extend(test_local)

        folds.append((np.array(train_idx_fold), np.array(test_idx_fold)))

    return folds, X_all, y_all


def optimize_hyperparameters_stratified_night(
    this_hypnos,
    this_feats,
    stage_mapping,
    n_splits=3,
    n_iter=20,
    n_jobs=-1,
    random_state=None
):
    """
    Optimizes hyperparameters on the entire dataset (all nights combined),
    using night-stratified K-folds (so each fold is balanced in classes
    within each night). NO CALIBRATION of the model.

    Earlier, less-modular iteration - superseded by optimize_and_calibrate_night.

    Returns
    -------
    acc, kappa, cm, best_estimator
    """
    folds, X_all, y_all = create_night_stratified_folds(
        this_feats=this_feats,
        this_hypnos=this_hypnos,
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    y_all_mapped = np.array([stage_mapping[label] for label in y_all])
    nstages = len(np.unique(list(stage_mapping.values())))

    xgb_classifier = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=nstages,
        eval_metric='mlogloss'
    )

    param_space = {
        'max_depth': (3, 20),
        'learning_rate': (0.01, 1.0),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'gamma': (0.1, 1),
        'min_child_weight': (1, 10)
    }

    bayes_search = BayesSearchCV(
        xgb_classifier,
        param_space,
        n_iter=n_iter,
        cv=folds,
        n_jobs=n_jobs,
        n_points=10,
        verbose=0,
        random_state=random_state
    )

    max_retries = 5
    best_estimator = None
    for attempt in range(max_retries):
        try:
            bayes_search.fit(X_all, y_all_mapped)
            best_estimator = bayes_search.best_estimator_
            break
        except Exception as e:
            warnings.warn(f"[Attempt {attempt+1}] BayesSearchCV failed: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying Bayesian optimization (attempt {attempt+2} of {max_retries})...")
            else:
                print("Max retries reached. Using default XGBClassifier.")

    if best_estimator is None:
        best_estimator = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=nstages,
            eval_metric='mlogloss'
        )
        best_estimator.fit(X_all, y_all_mapped)

    y_pred = best_estimator.predict(X_all)
    sample_weights = compute_sample_weight('balanced', y=y_all_mapped)

    acc = balanced_accuracy_score(y_all_mapped, y_pred, sample_weight=sample_weights)
    kappa = cohen_kappa_score(y_all_mapped, y_pred, sample_weight=sample_weights)
    cm = confusion_matrix(y_all_mapped, y_pred, normalize='true', sample_weight=sample_weights)

    return acc, kappa, cm, best_estimator


def optimize_hyperparameters_stratified_night_calibrated(
    this_hypnos,
    this_feats,
    stage_mapping,
    n_splits=3,
    n_iter=20,
    cal_fraction=0.3,
    n_jobs=-1,
    random_state=None
):
    """
    Optimizes hyperparameters on an optimization set (obtained by splitting
    each night's data), using night-stratified K-folds, and then calibrates
    the best model on a hold-out calibration set. The full dataset is the
    union of the optimization and calibration data.

    Earlier, less-modular iteration - superseded by optimize_and_calibrate_night
    (which groups folds by night with StratifiedGroupKFold instead of
    splitting each night independently before building folds).

    Assumptions
    -----------
    - Each element of this_feats is (n_features, n_epochs_in_that_night)
    - Each element of this_hypnos is a label array (or list) for that night

    Returns
    -------
    acc, kappa, cm, calibrated_model
    """
    X_opt_list, y_opt_list = [], []
    X_cal_list, y_cal_list = [], []

    for feats, hypnos in zip(this_feats, this_hypnos):
        y_night = np.array([stage_mapping[label] for label in hypnos])
        feats_T = feats.T  # shape becomes (n_epochs, n_features)

        X_night_opt_T, X_night_cal_T, y_night_opt, y_night_cal = train_test_split(
            feats_T, y_night, test_size=cal_fraction,
            stratify=y_night, random_state=random_state
        )
        X_night_opt = X_night_opt_T.T
        X_night_cal = X_night_cal_T.T

        X_opt_list.append(X_night_opt)
        y_opt_list.append(y_night_opt)
        X_cal_list.append(X_night_cal)
        y_cal_list.append(y_night_cal)

    folds, X_opt_all, y_opt_all = create_night_stratified_folds(
        this_feats=X_opt_list,
        this_hypnos=[np.array(night) for night in y_opt_list],
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    X_cal_all = np.hstack(X_cal_list)  # each X_cal is (n_features, n_epochs) -> (n_features, total_epochs)
    X_cal_all = X_cal_all.T  # now (total_cal_epochs, n_features)
    y_cal_all = np.hstack(y_cal_list)

    X_full = np.vstack((X_opt_all, X_cal_all))
    y_full = np.hstack((y_opt_all, y_cal_all))

    nstages = len(np.unique(list(stage_mapping.values())))
    xgb_classifier = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=nstages,
        eval_metric='mlogloss'
    )

    param_space = {
        'max_depth': (3, 20),
        'learning_rate': (0.01, 1.0),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'gamma': (0.1, 1),
        'min_child_weight': (1, 10)
    }

    bayes_search = BayesSearchCV(
        xgb_classifier,
        param_space,
        n_iter=n_iter,
        cv=folds,
        n_jobs=n_jobs,
        n_points=10,
        verbose=0,
        random_state=random_state
    )

    max_retries = 5
    best_estimator = None
    for attempt in range(max_retries):
        try:
            bayes_search.fit(X_opt_all, y_opt_all)
            best_estimator = bayes_search.best_estimator_
            break
        except Exception as e:
            warnings.warn(f"[Attempt {attempt+1}] BayesSearchCV failed: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying Bayesian optimization (attempt {attempt+2} of {max_retries})...")
            else:
                print("Max retries reached. Using default XGBClassifier.")

    if best_estimator is None:
        best_estimator = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=nstages,
            eval_metric='mlogloss'
        )
        best_estimator.fit(X_opt_all, y_opt_all)

    # Retrain best estimator on the entire optimization set.
    best_estimator.fit(X_opt_all, y_opt_all)

    # Calibrate the model on the hold-out calibration set.
    frozen_estimator = FrozenEstimator(best_estimator)
    calibrated_model = CalibratedClassifierCV(frozen_estimator, method='isotonic')
    calibrated_model.fit(X_cal_all, y_cal_all)

    y_pred = calibrated_model.predict(X_full)
    sample_weights = compute_sample_weight('balanced', y=y_full)

    acc = balanced_accuracy_score(y_full, y_pred, sample_weight=sample_weights)
    kappa = cohen_kappa_score(y_full, y_pred, sample_weight=sample_weights)
    cm = confusion_matrix(y_full, y_pred, normalize='true', sample_weight=sample_weights)

    return acc, kappa, cm, calibrated_model


def split_data_by_night(this_feats, this_hypnos, cal_fraction, random_state, stage_mapping):
    """
    For each night, convert features (n_features, n_epochs) to samples-as-rows
    (n_epochs, n_features), map labels via stage_mapping (ensuring integer
    type), and split into optimization and calibration sets. Also returns a
    group vector for the optimization set equal to the night index.

    Returns
    -------
    X_opt_list, y_opt_list, groups_list, X_cal_list, y_cal_list : lists, one entry per night
    """
    X_opt_list, y_opt_list, groups_list = [], [], []
    X_cal_list, y_cal_list = [], []

    for night_idx, (feats, hypnos) in enumerate(zip(this_feats, this_hypnos)):
        X = feats.T
        y = np.array([int(stage_mapping[label]) for label in hypnos]).ravel()
        X_opt, X_cal, y_opt, y_cal = train_test_split(
            X, y, test_size=cal_fraction, stratify=y, random_state=random_state
        )
        X_opt_list.append(X_opt)
        y_opt_list.append(y_opt)
        groups_list.append(np.full(len(y_opt), night_idx))
        X_cal_list.append(X_cal)
        y_cal_list.append(y_cal)

    return X_opt_list, y_opt_list, groups_list, X_cal_list, y_cal_list


def create_cv_folds(X_opt_all, y_opt_all, groups, n_splits, random_state):
    """
    Using StratifiedGroupKFold, create cross-validation folds on the combined
    optimization data (grouped by night, so a night never straddles a fold's
    train/test split).

    Returns
    -------
    folds : list of (train_idx, test_idx)
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(sgkf.split(X_opt_all, y_opt_all, groups))
    return folds


def optimize_and_calibrate_night(this_hypnos, this_feats, stage_mapping, n_splits=3, n_iter=20,
                                  cal_fraction=0.3, n_jobs=-1, random_state=None):
    """
    Splits data from each night (features of shape (n_features, n_epochs))
    into an optimization set and a hold-out calibration set, then:
      1. Combines optimization data across nights and creates group labels.
      2. Uses StratifiedGroupKFold to create CV folds (class balance across
         nights, no night straddling train/test).
      3. Runs Bayesian hyperparameter tuning (BayesSearchCV) with XGBoost on
         the optimization set.
      4. Retrains the best estimator on the full optimization set.
      5. Calibrates the model on the hold-out calibration set (isotonic).
      6. Evaluates the final calibrated model on the union of optimization
         and calibration data.

    This is the cross-night staging function used in production in the
    original notebook's training loop.

    Parameters
    ----------
    this_hypnos : list of np.ndarray
        label arrays, one per night
    this_feats : list of np.ndarray
        feature matrices, one per night, each (n_features, n_epochs)
    stage_mapping : dict
        maps stage label strings to integer class ids

    Returns
    -------
    acc : float
        balanced accuracy on the full dataset (optimization + calibration)
    kappa : float
    cm : np.ndarray
        normalized confusion matrix
    calibrated_model : CalibratedClassifierCV
        the final, optimized and calibrated model
    """
    X_opt_list, y_opt_list, groups_list, X_cal_list, y_cal_list = split_data_by_night(
        this_feats, this_hypnos, cal_fraction, random_state, stage_mapping
    )

    X_opt_all = np.vstack(X_opt_list)
    y_opt_all = np.concatenate(y_opt_list)
    groups = np.concatenate(groups_list)

    try:
        folds = create_cv_folds(X_opt_all, y_opt_all, groups, n_splits, random_state)
    except ValueError as e:
        # If a group (night) has too few samples for n_splits, reduce n_splits accordingly.
        new_splits = max(2, n_splits - 1)
        warnings.warn(f"Reducing n_splits from {n_splits} to {new_splits} due to error: {e}")
        folds = create_cv_folds(X_opt_all, y_opt_all, groups, new_splits, random_state)

    X_cal_all = np.vstack(X_cal_list)
    y_cal_all = np.concatenate(y_cal_list)
    X_full = np.vstack((X_opt_all, X_cal_all))
    y_full = np.concatenate((y_opt_all, y_cal_all))

    nstages = len(np.unique(list(stage_mapping.values())))
    base_model = xgb.XGBClassifier(objective='multi:softprob', num_class=nstages, eval_metric='mlogloss')
    param_space = {
        'max_depth': (3, 20),
        'learning_rate': (0.01, 1.0),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'gamma': (0.1, 1),
        'min_child_weight': (1, 10)
    }
    bayes_search = BayesSearchCV(
        base_model, param_space, n_iter=n_iter, cv=folds,
        n_jobs=n_jobs, n_points=10, verbose=0, random_state=random_state
    )
    max_retries = 5
    best_model = None
    for attempt in range(max_retries):
        try:
            bayes_search.fit(X_opt_all, y_opt_all)
            best_model = bayes_search.best_estimator_
            break
        except Exception as e:
            warnings.warn(f"[Attempt {attempt+1}] BayesSearchCV failed: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying Bayesian optimization (attempt {attempt+2} of {max_retries})...")
            else:
                print("Max retries reached. Using default XGBClassifier.")
    if best_model is None:
        best_model = xgb.XGBClassifier(objective='multi:softprob', num_class=nstages, eval_metric='mlogloss')
        best_model.fit(X_opt_all, y_opt_all)

    # Retrain best_model on the full optimization set
    best_model.fit(X_opt_all, y_opt_all)

    # Calibrate the model on the hold-out calibration set.
    frozen_model = FrozenEstimator(best_model)
    calibrated_model = CalibratedClassifierCV(frozen_model, method='isotonic')
    calibrated_model.fit(X_cal_all, y_cal_all)

    # Evaluate on the full dataset (optimization U calibration)
    y_pred = calibrated_model.predict(X_full)
    sw = compute_sample_weight('balanced', y=y_full)
    acc = balanced_accuracy_score(y_full, y_pred, sample_weight=sw)
    kappa = cohen_kappa_score(y_full, y_pred, sample_weight=sw)
    cm = confusion_matrix(y_full, y_pred, normalize='true', sample_weight=sw)

    return acc, kappa, cm, calibrated_model
