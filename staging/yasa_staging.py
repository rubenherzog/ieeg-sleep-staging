#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sleep staging with YASA's pre-trained SleepStaging model, used as a
comparison/baseline against the catch22+XGBoost pipeline in single_night.py
and cross_night_*.py.

`run_yasa_staging` is a focused extraction of the YASA-staging block inside
`process_raw_sleep_data` in the original WF_sleep_report.ipynb (cell 3, lines
~390-464). The original function is monolithic: it also computes
spectrograms, bandpower, spindle/slow-wave detection and writes an MNE HTML
report - none of that is staging, so it was left out. The staging logic
itself (yasa.SleepStaging call, prediction, metrics) is unchanged.
"""
import numpy as np
import pandas as pd
import yasa
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight


def run_yasa_staging(raw, eeg_ch, eog_ch, emg_ch, expert_hypno, sleep_stages, ref_ch=None):
    """
    Runs YASA's SleepStaging on a single EEG channel and compares the
    prediction against the expert (manual) hypnogram.

    Parameters
    ----------
    raw : mne.io.Raw
        EEG raw object, already cropped to the scored portion of the night
    eeg_ch : str
        name of the EEG channel to use for staging
    eog_ch : str
        name of the EOG channel (passed to yasa.SleepStaging)
    emg_ch : str
        name of the EMG channel (passed to yasa.SleepStaging)
    expert_hypno : array-like of str
        manual/expert hypnogram, one label per 30s epoch, same stage strings
        as `sleep_stages` (e.g. "W", "N1", "N2", "N3", "R")
    sleep_stages : list of str
        the full set of possible stage labels, e.g. ['W', 'N1', 'N2', 'N3', 'R']
    ref_ch : str or None
        if given, re-references `raw` to this channel before staging
        (mirrors the optional re-referencing step in the original notebook)

    Returns
    -------
    table : pandas.DataFrame
        columns: 'Human', 'Predicted', 'Confidence', plus one hypnodensity
        probability column per stage (as returned by yasa's predict_proba)
    acc : float
        balanced accuracy of predicted vs. expert hypnogram
    kappa : float
        Cohen's kappa of predicted vs. expert hypnogram
    cm : np.ndarray
        normalized confusion matrix (labels ordered as `sleep_stages`)
    """
    staging_raw = raw.copy()
    staging_raw.load_data(verbose=False)
    if ref_ch:
        staging_raw.set_eeg_reference(ref_channels=[ref_ch], verbose='error')

    sls = yasa.SleepStaging(staging_raw, eeg_name=eeg_ch, eog_name=eog_ch, emg_name=emg_ch)
    pred_hypno = sls.predict()
    hypnodensities = sls.predict_proba()
    confidence = hypnodensities.max(1)

    expert_hypno = np.asarray(expert_hypno)
    diff_exp_pred = len(expert_hypno) - len(pred_hypno)
    if diff_exp_pred > 0:
        expert_hypno = expert_hypno[:len(pred_hypno)]
    if diff_exp_pred < 0:
        pred_hypno = pred_hypno[:len(expert_hypno)]
        confidence = confidence[:len(expert_hypno)]

    df_pred = pd.DataFrame({'Human': expert_hypno, 'Predicted': pred_hypno, 'Confidence': confidence})
    table = pd.concat([df_pred.reset_index(drop=True), hypnodensities.reset_index(drop=True)], axis=1)

    sample_weights = compute_sample_weight(class_weight='balanced', y=expert_hypno)
    cm = confusion_matrix(expert_hypno, pred_hypno, labels=sleep_stages, normalize='true', sample_weight=sample_weights)
    acc = balanced_accuracy_score(expert_hypno, pred_hypno, sample_weight=sample_weights)
    kappa = cohen_kappa_score(expert_hypno, pred_hypno, sample_weight=sample_weights)

    return table, acc, kappa, cm
