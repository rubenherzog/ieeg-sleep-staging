#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-night sleep staging (simple variant): trains on a single night, tests
on the rest of the nights of the same subject.

Migrated from WF_cross_night_staging.py, with one mechanical change: both
functions originally read a `stage_mapping` dict from a module-level global
variable. Here it is an explicit parameter instead, so the module has no
hidden state - same behavior, just no global coupling. Everything else
(logic, hyperparameter search space, retry behavior) is unchanged.

`cross_night_prediction_hyperpar_opt` is the variant actually used in the
original script's main loop (the simpler `cross_night_prediction`, without
Bayesian hyperparameter search, was left commented out there); both are
migrated as-is.
"""
import warnings

import numpy as np
import xgboost as xgb
from skopt import BayesSearchCV
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight


def cross_night_prediction(this_hypnos, this_feats, params, stage_mapping):
    """
    Evaluates an XGBoost model using leave-one-out (one night for training,
    rest for testing) cross-validation across multiple nights, with fixed
    hyperparameters (no search).

    Parameters
    ----------
    this_hypnos : list
        list of arrays (or lists) of hypnogram labels per night
    this_feats : list
        list of feature arrays per night
    params : dict
        XGBoost parameters for training
    stage_mapping : dict
        maps stage label strings (e.g. "W", "N1", ...) to integer class ids

    Returns
    -------
    this_acc : np.array
        balanced accuracy for each leave-one-night-out split
    this_kappa : np.array
        Cohen's kappa for each split
    this_cms : np.array
        (nstages x nstages x nnights) confusion matrices
    """
    nnights = len(this_hypnos)
    nstages = len(np.unique(list(stage_mapping.values())))

    this_cms = np.zeros((nstages, nstages, nnights))
    this_acc = np.zeros(nnights)
    this_kappa = np.zeros(nnights)

    splits_one_train = []
    for train in range(nnights):
        test = [i for i in range(nnights) if i != train]
        splits_one_train.append((train, test))

    it = 0
    for train, test in splits_one_train:
        night2train = this_feats[train]
        hypnos2train = this_hypnos[train]
        hypno_vec = np.array([stage_mapping[label] for label in hypnos2train])

        dtrain = xgb.DMatrix(night2train.T, label=hypno_vec)
        classifier = xgb.train(params, dtrain)

        night2test = np.hstack([this_feats[x] for x in test])
        hypnos2test = np.hstack([this_hypnos[x] for x in test])
        hypno_vec_test = np.array([stage_mapping[label] for label in hypnos2test])

        dtest = xgb.DMatrix(night2test.T, label=hypno_vec_test)
        y_probas = classifier.predict(dtest)
        y_pred = [np.argmax(prob) for prob in y_probas]

        sample_weights = compute_sample_weight(class_weight='balanced', y=hypno_vec_test)
        this_acc[it] = balanced_accuracy_score(hypno_vec_test, y_pred, sample_weight=sample_weights)
        this_kappa[it] = cohen_kappa_score(hypno_vec_test, y_pred, sample_weight=sample_weights)
        this_cms[:, :, it] = confusion_matrix(hypno_vec_test, y_pred, normalize='true', sample_weight=sample_weights)

        print('Diagonal of Confusion Matrix for split', it, ':')
        print(np.diag(this_cms[:, :, it]))
        it += 1

    return this_acc, this_kappa, this_cms


def cross_night_prediction_hyperpar_opt(this_hypnos, this_feats, n_iter, n_jobs, stage_mapping):
    """
    Evaluates an XGBoost model using leave-one-out (one night for training,
    rest for testing) cross-validation across multiple nights, with Bayesian
    hyperparameter optimization on the training night.

    For each split:
      1. Bayesian optimization (via BayesSearchCV) is performed on the
         training night using a 3-fold CV.
      2. The best estimator is used to predict the test set (all other
         nights combined).
      3. Performance metrics (balanced accuracy, Cohen's kappa, normalized
         confusion matrix) are computed on the test set.

    If the Bayesian optimization fails (e.g. due to a worker termination),
    the function retries up to 10 times, falling back to a default
    XGBClassifier if all attempts fail.

    Parameters
    ----------
    this_hypnos : list
        list of arrays (or lists) of hypnogram labels per night
    this_feats : list
        list of feature arrays per night
    n_iter : int
        number of BayesSearchCV iterations
    n_jobs : int
        parallel jobs for BayesSearchCV
    stage_mapping : dict
        maps stage label strings to integer class ids

    Returns
    -------
    this_acc : np.array
    this_kappa : np.array
    this_cms : np.array
        (nstages x nstages x nnights)
    """
    nnights = len(this_hypnos)
    nstages = len(np.unique(list(stage_mapping.values())))

    this_cms = np.zeros((nstages, nstages, nnights))
    this_acc = np.zeros(nnights)
    this_kappa = np.zeros(nnights)

    splits_one_train = []
    for train in range(nnights):
        test = [i for i in range(nnights) if i != train]
        splits_one_train.append((train, test))

    it = 0
    for train, test in splits_one_train:
        # -----------------------
        # Prepare training data
        # -----------------------
        night2train = this_feats[train]
        hypnos2train = this_hypnos[train]
        y_train = np.array([stage_mapping[label] for label in hypnos2train])
        X_train = night2train.T

        # -----------------------------------------------------
        # Bayesian Optimization on the training set using XGBClassifier
        # -----------------------------------------------------
        xgb_classifier = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=nstages,
            eval_metric='mlogloss'
        )

        param_space = {
            "max_depth": (3, 20),
            "learning_rate": (0.01, 1.0),
            "subsample": (0.5, 1.0),
            "colsample_bytree": (0.5, 1.0),
            "gamma": (0.1, 1),
            "min_child_weight": (1, 10),
        }

        bayes_search = BayesSearchCV(
            xgb_classifier,
            param_space,
            n_iter=n_iter,
            cv=3,
            n_jobs=n_jobs,
            n_points=10,
            verbose=0
        )

        # Try up to max_retries times if bayesian optimization fails.
        max_retries = 10
        best_estimator = None
        for attempt in range(max_retries):
            try:
                bayes_search.fit(X_train, y_train)
                best_estimator = bayes_search.best_estimator_
                break
            except Exception as e:
                warnings.warn(f"Bayesian optimization attempt {attempt+1} failed with error: {e}")
                if attempt < max_retries - 1:
                    print(f"Retrying Bayesian optimization (attempt {attempt+2} of {max_retries})...")
                else:
                    print("Max retries reached. Falling back to default XGBClassifier without hyperparameter optimization.")

        if best_estimator is None:
            best_estimator = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=nstages,
                eval_metric='mlogloss'
            )
            best_estimator.fit(X_train, y_train)

        # -----------------------
        # Prepare testing data
        # -----------------------
        night2test = np.hstack([this_feats[x] for x in test])
        hypnos2test = np.hstack([this_hypnos[x] for x in test])
        y_test = np.array([stage_mapping[label] for label in hypnos2test])
        X_test = night2test.T

        # -----------------------
        # Prediction and Metrics
        # -----------------------
        y_pred = best_estimator.predict(X_test)

        sample_weights = compute_sample_weight(class_weight='balanced', y=y_test)
        this_acc[it] = balanced_accuracy_score(y_test, y_pred, sample_weight=sample_weights)
        this_kappa[it] = cohen_kappa_score(y_test, y_pred, sample_weight=sample_weights)
        this_cms[:, :, it] = confusion_matrix(y_test, y_pred, normalize='true', sample_weight=sample_weights)

        print('Diagonal of Confusion Matrix for split', it, ':')
        print(np.diag(this_cms[:, :, it]))
        it += 1

    return this_acc, this_kappa, this_cms
