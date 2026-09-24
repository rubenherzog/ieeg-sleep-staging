#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-night sleep staging: extracts catch22 features, trains/evaluates an
XGBoost classifier with leave-one-epoch-out cross-validation within the same
night, calibrates the output probabilities (Platt scaling), and computes
per-epoch information-theory metrics (hypnodensity entropy, KL-divergence
between consecutive epochs).

Migrated as-is from codes_for_macro/catch_stages.py (the version with the
on-disk cache, a superset of the root/Anthony_files copies).
"""
import os
import time
from copy import deepcopy

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import delayed, Parallel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut
from sklearn.utils.class_weight import compute_sample_weight

from staging.catch22_features import get_catch22_from_epochs


def hypnos_from_epochs(epochs, hypnogram, sleep_stages, ch_names, pc_thr=None, pathtosave=None, ncpus=12):
    """
    Parameters
    ----------
    epochs : np.array float64
        nepochs x channels x timepoints
    hypnogram : list with strings
        len(hypnogram) = nepochs with the label of each epoch
    sleep_stages : list of strings
        list with the name of each sleep stage
    pc_thr : threshold on explained variance of PCA to keep components. If None, no PCA is performed
    pathtosave : string
        path and name to save output
    ncpus : int, optional
        number of cpus to use. The default is 12.

    Returns
    -------
    dataframe with results, confusion matrix, balanced accuracy and kappa
    """

    # -- Early check if the files to be saved already exist --
    if pathtosave is not None:
        csv_file = f"{pathtosave}_stages22_hypnodensities.csv"
        classification_file = f"{pathtosave}_classification_output.npz"
        feats_and_hypno_file = f"{pathtosave}_feats_and_hypno.npz"

        # If all three files exist, load and return them
        if (os.path.exists(csv_file) and
                os.path.exists(classification_file) and
                os.path.exists(feats_and_hypno_file)):

            print('Data in disk. Loading ...')
            outputdf = pd.read_csv(csv_file)

            data_classification = np.load(classification_file)
            acc = data_classification['acc'].item()
            kappa = data_classification['kappa'].item()
            aux_cm = data_classification['cm']

            return outputdf, aux_cm, acc, kappa

    nstages = len(sleep_stages)
    # extracting features
    feats = get_catch22_from_epochs(epochs, ncpus=ncpus)
    # Perform PCA
    if not (pc_thr is None):
        pca = PCA()
        pca_feats = pca.fit_transform(feats.T).T  # Transpose feats for PCA and transpose back
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        npcs = np.sum(cumulative_variance <= pc_thr)
        feats = pca_feats[:npcs + 1, :]
        print(npcs)

    # This mapping and remapping is to get the classifier the input in its desired format
    # and to deal with cases where some sleep stages were not present
    stage_mapping = {label: idx for idx, label in enumerate(sleep_stages)}  # transforms string stages to integers
    y_int = np.array([stage_mapping[label] for label in hypnogram])
    # re mapping to avoid problems with xgboost if the number of classes is different from the maximum class id
    stage_re_mapping = {label: idx for idx, label in enumerate(np.unique(y_int))}
    y_int = np.array([stage_re_mapping[label] for label in y_int])

    # ---------- Classification
    start_time = time.time()
    acc, kappa, cm, y_probas, loo_y_pred = loo_xgboost_multiclass_par(feats.T, y_int, ncpus)
    print('Stage prediction in ' + "{:.2f}".format(time.time() - start_time) + ' s')

    # --------- Calibrating probabilities with Platt scaling
    scores = np.vstack((y_probas))
    lr = LogisticRegression()
    lr.fit(scores, y_int)  # y_int is the true labels
    calibrated_classifier = CalibratedClassifierCV(lr, method='sigmoid', cv='prefit', n_jobs=ncpus)
    calibrated_classifier.fit(scores, y_int)
    hypnodensities = calibrated_classifier.predict_proba(scores)

    # --------- Computing information theory metrics
    # they don't need to be corrected, as they sum 0 in the series
    hd_entropy = [-sum(p * np.log2(p) for p in probas if p != 0) for probas in hypnodensities]
    log_ratio = np.log2(hypnodensities[:-1] / hypnodensities[1:])
    td_dkl = np.sum(hypnodensities[:-1] * log_ratio, axis=1)  # Dkl between consecutive epochs

    # --------- Correcting confusion matrix and hypnodensities in case the number of stages was less than the total number of stages
    this_nstages = len(np.unique(hypnogram))
    if this_nstages < nstages:  # requires reshape
        this_stages = np.unique(hypnogram)
        this_cm_ids = np.unique(np.array([stage_mapping[label] for label in this_stages]))
        corr_hypnos = np.zeros((nstages, len(hypnodensities)))
        corr_scores = np.zeros((nstages, len(hypnodensities)))
        for xi in range(this_nstages):
            corr_hypnos[this_cm_ids[xi]] = hypnodensities[:, xi]
            corr_scores[this_cm_ids[xi]] = scores[:, xi]
        aux_cm = np.zeros((nstages, nstages))
        for xi in range(this_nstages):
            for yi in range(this_nstages):
                aux_cm[this_cm_ids[xi], this_cm_ids[yi]] = cm[xi, yi]
    else:
        corr_scores = scores
        corr_hypnos = hypnodensities.T
        aux_cm = cm

    # Saving
    data2df = {'stage': hypnogram,
               **{f'P({stage})': corr_hypnos[i] for i, stage in enumerate(sleep_stages)},
               'entropy': hd_entropy,
               'dkl': np.append(td_dkl, 0)}
    outputdf = pd.DataFrame(data2df)
    if not (pathtosave is None):
        outputdf.to_csv(pathtosave + '_stages22_hypnodensities.csv', index=False)
        np.savez(pathtosave + '_classification_output', acc=acc, kappa=kappa, cm=aux_cm, scores=corr_scores)
        np.savez(pathtosave + '_feats_and_hypno', feats=feats, hypno=hypnogram, ch_names=ch_names)

    return outputdf, aux_cm, acc, kappa


def loo_train_and_predict(x_train, y_train, x_test, y_test, params):
    """
    Helper function to train an XGBoost model and predict. Used as the
    parallel worker of loo_xgboost_multiclass_par.
    """
    dtrain = xgb.DMatrix(x_train, label=y_train)
    dtest = xgb.DMatrix(x_test, label=y_test)
    try:
        classifier = xgb.train(params, dtrain)
        y_pred = classifier.predict(dtest)
    except Exception:
        y_pred = np.zeros((len(y_test), len(np.unique(y_train))))
    return y_pred


def loo_xgboost_multiclass_par(x, y, ncpus=4):
    """
    Leave-one-out cross-validated XGBoost multi-class classifier, parallelized
    across folds with joblib. This is the classification engine used in
    production by hypnos_from_epochs.
    """
    params = {
        'objective': 'multi:softprob',
        'num_class': len(np.unique(y)),
        'eval_metric': 'mlogloss',
        'learning_rate': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'min_child_weight': 1,
        'n_jobs': -1
    }

    cv = LeaveOneOut()
    y_final = deepcopy(y)

    results = Parallel(n_jobs=ncpus)(delayed(loo_train_and_predict)(
        x[train], y[train], x[test], y[test], params
    ) for train, test in cv.split(x, y))

    y_probas = results

    sample_weights = compute_sample_weight(class_weight='balanced', y=y_final)
    loo_y_pred = [np.argmax(x, axis=1) for x in y_probas]
    loo_y_pred = [item for sublist in loo_y_pred for item in sublist]

    acc = balanced_accuracy_score(y_final, loo_y_pred, sample_weight=sample_weights)
    kappa = cohen_kappa_score(y_final, loo_y_pred, sample_weight=sample_weights)
    cm = confusion_matrix(y_final, loo_y_pred, normalize='true', sample_weight=sample_weights)

    return acc, kappa, cm, y_probas, loo_y_pred


def loo_xgboost_multiclass(x, y):
    """
    Serial (non-parallel) equivalent of loo_xgboost_multiclass_par. Not used
    in the active pipeline; kept as a fallback/debug reference, same as in
    the original repo.
    """
    params = {
        'objective': 'multi:softprob',
        'num_class': len(np.unique(y)),
        'eval_metric': 'mlogloss',
        'learning_rate': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'min_child_weight': 1,
        'n_jobs': -1
    }

    cv = LeaveOneOut()
    y_probas = []
    y_final = deepcopy(y)

    for (train, test) in cv.split(x, y):
        x_train = x[train]
        x_test = x[test]

        dtrain = xgb.DMatrix(x_train, label=y[train])
        dtest = xgb.DMatrix(x_test, label=y[test])

        try:
            classifier = xgb.train(params, dtrain)
            y_pred = classifier.predict(dtest)
            y_probas.append(y_pred)
        except Exception:
            y_probas.append(np.zeros(len(np.unique(y))))

    sample_weights = compute_sample_weight(class_weight='balanced', y=y_final)
    loo_y_pred = [np.argmax(x) for x in y_probas]

    acc = balanced_accuracy_score(y_final, loo_y_pred, sample_weight=sample_weights)
    kappa = cohen_kappa_score(y_final, loo_y_pred, sample_weight=sample_weights)
    cm = confusion_matrix(y_final, loo_y_pred, normalize='true', sample_weight=sample_weights)

    return acc, kappa, cm, y_probas, loo_y_pred
