#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-hoc aggregation of staging results already saved to disk: reads the
per-subject/night CSVs produced by yasa_staging.py (run_yasa_staging) and
single_night.py (hypnos_from_epochs), and builds one comparison table across
methods (YASA on Cz, YASA on C3|C4, catch22).

Migrated as-is from WF_sleep_report.ipynb (cell 12). Only the "main loop"
at the end of that cell (which built `df` for one specific run) was left
out - it wasn't a reusable function, it was a script; see
scripts/04_yasa_staging.py for the equivalent, parametrized loop.

Note: `datafold` here is the same thing as `PROCESSED_DATA_DIR` /
`config.PROCESSED_DATA_DIR` elsewhere in this repo - the folder containing
the per-subject/night CSV outputs.
"""
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight


def flatten_metrics(aux_cm, norm_freq):
    """Flattens the confusion matrix diagonal and normalized frequencies for DataFrame insertion."""
    flat_aux_cm = aux_cm.tolist()
    flat_norm_freq = norm_freq.tolist()
    return flat_aux_cm + flat_norm_freq


def load_data_and_compute_metrics(filepath, stage_mapping, columns=None):
    """
    Loads a single staging-result CSV and computes balanced accuracy,
    kappa, per-stage confusion-matrix diagonal, and normalized stage
    frequency.

    Parameters
    ----------
    filepath : str
        path to a "*yasa_automated_scoring_*.csv" (columns 'Human'/'Predicted')
        or a "*_stages22_hypnodensities.csv" (columns 'stage' + 'P(<stage>)')
    stage_mapping : dict
        maps stage label strings to integer class ids
    columns : list of str or None
        if given, treats `filepath` as a catch22 hypnodensity CSV and reads
        the predicted stage as the argmax over these 'P(<stage>)' columns;
        if None, treats it as a YASA CSV with 'Human'/'Predicted' columns

    Returns
    -------
    aux_bacc : float
    aux_kappa : float
    cm_diag : np.ndarray
        diagonal of the normalized confusion matrix
    norm_freq : np.ndarray
        normalized frequency of each true stage (np.bincount(y) / len(y))
    """
    this_data = pd.read_csv(filepath)

    if columns:
        this_y = np.array([stage_mapping[label] for label in list(this_data['stage'].dropna())])
        max_id = this_data[columns].idxmax(axis=1)
        this_x = [re.search(r'\((.*?)\)', item).group(1) for item in max_id]
        this_x = np.array([stage_mapping[label] for label in this_x])
    else:
        this_y = np.array([stage_mapping[label] for label in list(this_data['Human'].dropna())])
        this_x = np.array([stage_mapping[label] for label in list(this_data['Predicted'].dropna())])

    sample_weights = compute_sample_weight(class_weight='balanced', y=this_y)
    aux_cm = confusion_matrix(this_y, this_x, labels=None, normalize='true', sample_weight=sample_weights)
    aux_bacc = balanced_accuracy_score(this_y, this_x, sample_weight=sample_weights)
    aux_kappa = cohen_kappa_score(this_y, this_x, sample_weight=sample_weights)
    norm_freq = np.bincount(this_y) / len(this_y)

    return aux_bacc, aux_kappa, np.diag(aux_cm), norm_freq


def process_files(subs_list, s, n, file_in_fold, datafold, stage_mapping, columns_to_consider):
    """
    Collects metrics for a single subject/night across the three staging
    methods (YASA-Cz, YASA-C3|C4, catch22), if their result files exist in
    `file_in_fold`.

    Parameters
    ----------
    subs_list : list of str
        subject ids
    s : int
        index into subs_list for the subject to process
    n : int
        night index
    file_in_fold : list of str
        file names already listed from `datafold` (os.listdir(datafold))
    datafold : str
        directory containing the staging-result CSVs
    stage_mapping : dict
        maps stage label strings to integer class ids
    columns_to_consider : list of str
        'P(<stage>)' column names to use for the catch22 argmax, e.g.
        ['P(W)', 'P(N1)', 'P(N2)', 'P(N3)', 'P(R)']

    Returns
    -------
    aux_list : list of list
        one row per method found, each:
        [subject, night, method_name, BAcc, Kappa, <cm diagonal...>, <norm freq...>]
    """
    aux_list = []

    night_files = [f for f in file_in_fold if f.startswith(f"{subs_list[s]}_night-{n}")]

    cz_file = next((f for f in night_files if "Cz" in f), None)
    if cz_file:
        aux_bacc, aux_kappa, aux_cm, norm_freq = load_data_and_compute_metrics(
            os.path.join(datafold, cz_file), stage_mapping
        )
        aux_list.append([subs_list[s], n, 'YASA Cz', aux_bacc, aux_kappa] + flatten_metrics(aux_cm, norm_freq))

    c3c4_file = next((f for f in night_files if "C3" in f or "C4" in f), None)
    if c3c4_file:
        aux_bacc, aux_kappa, aux_cm, norm_freq = load_data_and_compute_metrics(
            os.path.join(datafold, c3c4_file), stage_mapping
        )
        aux_list.append([subs_list[s], n, 'YASA C3|C4', aux_bacc, aux_kappa] + flatten_metrics(aux_cm, norm_freq))

    catch22_file = next((f for f in night_files if "hypnodensities" in f), None)
    if catch22_file:
        aux_bacc, aux_kappa, aux_cm, norm_freq = load_data_and_compute_metrics(
            os.path.join(datafold, catch22_file), stage_mapping, columns=columns_to_consider
        )
        aux_list.append([subs_list[s], n, 'stages22', aux_bacc, aux_kappa] + flatten_metrics(aux_cm, norm_freq))

    return aux_list


# Column layout produced by flatten_metrics for the standard 5-stage mapping
# (W, N1, N2, N3, R) - useful when building a DataFrame from process_files rows.
DEFAULT_METRICS_COLUMNS = [
    'sub', 'night', 'method', 'BAcc', 'Kappa',
    'Acc W', 'Acc N1', 'Acc N2', 'Acc N3', 'Acc REM',
    'Norm Freq W', 'Norm Freq N1', 'Norm Freq N2', 'Norm Freq N3', 'Norm Freq REM',
]
