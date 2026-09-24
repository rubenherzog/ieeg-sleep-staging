#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generic (not staging-specific) cross-validated XGBoost classifiers/regressor,
migrated as-is from catch_stages.py.

None of these are called by the single-night or cross-night staging pipeline
(single_night.py, cross_night_simple.py, cross_night_calibrated.py) directly
- they were present in the original repo for other binary/multiclass/
regression analyses that reused the same catch22+XGBoost machinery. Kept
here, unmodified, as optional utilities: harmless to include, and matches
the "minimal innovation" principle of not discarding working code.
"""
import random

import numpy as np
import xgboost as xgb
from joblib import delayed, Parallel
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight


def cv_xgboost_binary(x, y, folds=5):
    params = {
        'objective': 'multi:softprob',
        'eval_metric': 'logloss',
        'num_class': 2,
        'learning_rate': 0.1,
        'max_depth': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
    }

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random.randint(0, (2**32 - 1)))
    aucs = []
    pr_score = []
    acc = []
    cm = []

    for (train, test) in cv.split(x, y):
        x_train = x[train]
        x_test = x[test]

        dtrain = xgb.DMatrix(x_train, label=y[train])
        dtest = xgb.DMatrix(x_test, label=y[test])

        classifier = xgb.train(params, dtrain)
        y_pred = classifier.predict(dtest)

        y_proba = y_pred.reshape((len(y_pred), len(np.unique(y[test]))))

        sample_weights = compute_sample_weight(class_weight='balanced', y=y[test])

        acc.append(balanced_accuracy_score(y[test], np.argmax(y_proba, axis=1),
                                            sample_weight=sample_weights))

        aucs.append(roc_auc_score(y[test], y_proba[:, 1],
                                   average='weighted', sample_weight=sample_weights))
        pr_score.append(average_precision_score(y[test], y_proba[:, 1],
                                                  sample_weight=sample_weights))

        cm.append(confusion_matrix(y[test], np.argmax(y_proba, axis=1),
                                    normalize='true', sample_weight=sample_weights))

    return np.mean(aucs), np.mean(acc), np.mean(pr_score), np.mean(cm, axis=0)


def cv_xgboost_binary_return_pred(x, y, folds=5):
    params = {
        'objective': 'multi:softprob',
        'eval_metric': 'logloss',
        'num_class': 2,
        'learning_rate': 0.1,
        'max_depth': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
    }

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random.randint(0, (2**32 - 1)))
    aucs = []
    acc = []
    cm = []
    test_list = []
    pred_list = []

    for (train, test) in cv.split(x, y):
        test_list.append(test)
        x_train = x[train]
        x_test = x[test]

        dtrain = xgb.DMatrix(x_train, label=y[train])
        dtest = xgb.DMatrix(x_test, label=y[test])

        classifier = xgb.train(params, dtrain)
        y_pred = classifier.predict(dtest)

        y_proba = y_pred.reshape((len(y_pred), len(np.unique(y))))
        test_pred = np.argmax(y_proba, axis=1)
        pred_list.append(test_pred)

        sample_weights = compute_sample_weight(class_weight='balanced', y=y[test])

        acc.append(balanced_accuracy_score(y[test], test_pred,
                                            sample_weight=sample_weights))

        aucs.append(roc_auc_score(y[test], y_proba[:, 1],
                                   average='weighted', sample_weight=sample_weights))

        cm.append(confusion_matrix(y[test], test_pred,
                                    normalize='true', sample_weight=sample_weights))

    return np.mean(aucs), np.mean(acc), np.mean(cm, axis=0), test_list, pred_list


def repeated_cv_xgboost_binary(x, y, nits=100, folds=5, ncpus=4):
    aux_out = Parallel(n_jobs=ncpus)(
        delayed(cv_xgboost_binary)(
            x, y, folds) for i in range(nits))
    aucs = [x[0] for x in aux_out]
    acc = [x[1] for x in aux_out]
    pr_score = [x[2] for x in aux_out]
    cm = [x[3] for x in aux_out]

    return aucs, acc, pr_score, cm


def shuffled_repeated_cv_xgboost_binary(x, y, nits=100, folds=5, ncpus=4):
    aux_out = Parallel(n_jobs=ncpus)(
        delayed(cv_xgboost_binary)(
            x, y[i], folds) for i in range(nits))
    aucs = [x[0] for x in aux_out]
    acc = [x[1] for x in aux_out]
    pr_score = [x[2] for x in aux_out]
    cm = [x[3] for x in aux_out]

    return aucs, acc, pr_score, cm


def cv_xgboost_multiclass(x, y, folds=5):
    params = {
        'objective': 'multi:softprob',
        'num_class': len(np.unique(y)),
        'eval_metric': 'mlogloss',
        'learning_rate': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'min_child_weight': 1
    }

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random.randint(0, (2**32 - 1)))
    aucs = []
    acc = []
    cm = []

    for (train, test) in cv.split(x, y):
        x_train = x[train]
        x_test = x[test]

        dtrain = xgb.DMatrix(x_train, label=y[train])
        dtest = xgb.DMatrix(x_test, label=y[test])

        classifier = xgb.train(params, dtrain)
        y_pred = classifier.predict(dtest)

        y_proba = y_pred.reshape((len(y_pred), len(np.unique(y))))

        sample_weights = compute_sample_weight(class_weight='balanced', y=y[test])

        acc.append(balanced_accuracy_score(y[test], np.argmax(y_proba, axis=1),
                                            sample_weight=sample_weights))

        aucs.append(roc_auc_score(y[test], y_proba, multi_class='ovr',
                                   average='weighted', sample_weight=sample_weights))

        cm.append(confusion_matrix(y[test], np.argmax(y_proba, axis=1),
                                    normalize='true', sample_weight=sample_weights))

    return np.mean(aucs), np.mean(acc), np.mean(cm, axis=0)


def cv_xgboost_multiclass_return_pred(x, y, folds=5):
    params = {
        'objective': 'multi:softprob',
        'num_class': len(np.unique(y)),
        'eval_metric': 'mlogloss',
        'learning_rate': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'min_child_weight': 1
    }

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random.randint(0, (2**32 - 1)))
    aucs = []
    acc = []
    cm = []
    test_list = []
    pred_list = []

    for (train, test) in cv.split(x, y):
        test_list.append(test)
        x_train = x[train]
        x_test = x[test]

        dtrain = xgb.DMatrix(x_train, label=y[train])
        dtest = xgb.DMatrix(x_test, label=y[test])

        classifier = xgb.train(params, dtrain)
        y_pred = classifier.predict(dtest)

        y_proba = y_pred.reshape((len(y_pred), len(np.unique(y))))
        test_pred = np.argmax(y_proba, axis=1)
        pred_list.append(test_pred)

        sample_weights = compute_sample_weight(class_weight='balanced', y=y[test])

        acc.append(balanced_accuracy_score(y[test], test_pred,
                                            sample_weight=sample_weights))

        aucs.append(roc_auc_score(y[test], y_proba, multi_class='ovr',
                                   average='weighted', sample_weight=sample_weights))

        cm.append(confusion_matrix(y[test], test_pred,
                                    normalize='true', sample_weight=sample_weights))

    return np.mean(aucs), np.mean(acc), np.mean(cm, axis=0), test_list, pred_list


def repeated_cv_xgboost_multi(x, y, nits=100, folds=5, ncpus=4):
    aux_out = Parallel(n_jobs=ncpus)(
        delayed(cv_xgboost_multiclass)(
            x, y, folds) for i in range(nits))
    aucs = [x[0] for x in aux_out]
    acc = [x[1] for x in aux_out]
    cm = [x[2] for x in aux_out]

    return aucs, acc, cm


def shuffled_repeated_cv_multi(x, y, nits=100, folds=5, ncpus=4):
    aux_out = Parallel(n_jobs=ncpus)(
        delayed(cv_xgboost_multiclass)(
            x, y[i], folds) for i in range(nits))
    aucs = [x[0] for x in aux_out]
    acc = [x[1] for x in aux_out]
    cm = [x[2] for x in aux_out]

    return aucs, acc, cm


def cv_xgboost_reg(x, y, folds=5):
    params = {
        'objective': 'reg:squarederror',
        'learning_rate': 0.1,
        'max_depth': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'missing': np.nan,
    }

    kf = KFold(n_splits=folds, shuffle=True, random_state=random.randint(0, (2**32 - 1)))
    rmses = []
    ypred = []
    pred_list = []

    for (train, test) in kf.split(x, y):
        x_train = x[train]
        x_test = x[test]
        y_train = y[train]
        y_test = y[test]
        pred_list.append(test)

        regressor = xgb.XGBRegressor(**params)
        regressor.fit(x_train, y_train)
        y_pred = regressor.predict(x_test)

        ypred.append(y_pred)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        rmses.append(rmse)

    pred_feat = np.zeros((len(y), folds)) * np.nan
    for f in range(folds):
        pred_feat[pred_list[f], f] = ypred[f]
    pred_feat = np.nanmean(pred_feat, axis=1)

    return pred_feat, np.mean(rmses)


def repeated_cv_xgboost_reg(x, y, nits=100, folds=5, ncpus=4):
    aux_out = Parallel(n_jobs=ncpus)(
        delayed(cv_xgboost_reg)(
            x, y, folds) for i in range(nits))
    ypred = [x[0] for x in aux_out]
    rmses = [x[1] for x in aux_out]

    return ypred, rmses


def balanced_cv_xgboost_binary(x, y, sampsize=20, nsamps=20, nits=100, folds=5, ncpus=4):
    labs = np.unique(y)
    nclasses = len(labs)
    full_nsamps = len(y)
    lab_ids = [np.where(np.array(y) == x)[0] for x in labs]
    ss_aucs = np.zeros((nits, nsamps))
    ss_accs = np.zeros((nits, nsamps))
    ss_cms = np.zeros((nits, nclasses, nclasses, nsamps))
    for s in range(nsamps):
        subsamp_ids = np.hstack(([random.sample(list(x), sampsize) for x in lab_ids]))
        bool_mask = np.zeros(full_nsamps, dtype=bool)
        bool_mask[subsamp_ids] = True
        ss_x = x[bool_mask, :]
        ss_y = y[bool_mask]
        ss_aucs[:, s], ss_accs[:, s], _, ss_cms[:, :, :, s] = repeated_cv_xgboost_binary(
            ss_x, ss_y, nits=nits, folds=folds, ncpus=ncpus)

    return ss_aucs, ss_accs, ss_cms


def shuffled_balanced_cv_xgboost_binary(x, y, sampsize=20, nsamps=20, nits=100, folds=5, ncpus=4):
    labs = np.unique(y)
    nclasses = len(labs)
    full_nsamps = np.shape(x)[0]
    lab_ids = [np.where(np.array(y) == x)[0] for x in labs]
    ss_aucs = np.zeros((nits, nsamps))
    ss_accs = np.zeros((nits, nsamps))
    ss_cms = np.zeros((nits, nclasses, nclasses, nsamps))
    for s in range(nsamps):
        subsamp_ids = np.hstack(([random.sample(list(x), sampsize) for x in lab_ids]))
        bool_mask = np.zeros(full_nsamps, dtype=bool)
        bool_mask[subsamp_ids] = True
        ss_x = x[bool_mask, :]
        ss_y = y[bool_mask]
        rand_y = [np.array(random.sample(list(ss_y), len(ss_y))) for x in range(nits)]
        ss_aucs[:, s], ss_accs[:, s], _, ss_cms[:, :, :, s] = shuffled_repeated_cv_xgboost_binary(
            ss_x, rand_y, nits=nits, folds=folds, ncpus=ncpus)

    return ss_aucs, ss_accs, ss_cms
