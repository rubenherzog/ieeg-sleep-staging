#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sleep staging with YASA's pre-trained SleepStaging model, used as a
comparison/baseline against the catch22+XGBoost pipeline in single_night.py
and cross_night_*.py.

Expert and predicted epochs are matched by time, never by position. See
staging/alignment.py for the reasons and the rules.
"""
import numpy as np
import pandas as pd
import yasa
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

from staging.alignment import crop_to_scored_portion, get_scored_epochs, match_epochs


def select_staging_montage(raw):
    """
    Selects the EEG, reference, EOG and EMG channels used for YASA staging.

    Central derivations against the contralateral mastoid are preferred:
    C3-M2 (with E1), then C4-M1 (with E2), then Cz, then the first EEG
    channel. Cz is added as a second EEG channel whenever it is available.

    Returns
    -------
    montage : dict
        'eeg' (list of str), 'ref' (channel name, or 'average' if there are
        no mastoids), 'eog' (str or None), 'emg' (str or None)
    """
    names = raw.ch_names
    eeg = [c for c, t in zip(names, raw.get_channel_types()) if t == 'eeg' and c not in ('M1', 'M2')]
    if not eeg:
        raise ValueError("No EEG channels.")
    mastoids = [c for c in ('M1', 'M2') if c in names]
    default_ref = mastoids[0] if mastoids else 'average'
    default_eog = next((c for c in ('E2', 'E1') if c in names), None)
    emg = next((c for c in names if 'EMG' in c), None)

    if {'C3', 'M2', 'E1'} <= set(names):
        eeg_ch, ref, eog = 'C3', 'M2', 'E1'
    elif {'C4', 'M1', 'E2'} <= set(names):
        eeg_ch, ref, eog = 'C4', 'M1', 'E2'
    else:
        eeg_ch = 'Cz' if 'Cz' in eeg else eeg[0]
        ref, eog = default_ref, default_eog

    eeg_chs = [eeg_ch]
    if 'Cz' in eeg and eeg_ch != 'Cz':
        eeg_chs.append('Cz')
    return {'eeg': eeg_chs, 'ref': ref, 'eog': eog, 'emg': emg}


def _as_labels(hypno):
    """Stage labels as W/N1/N2/N3/R, for YASA < 0.7 (array) and >= 0.7 (Hypnogram)."""
    hypno = getattr(hypno, 'hypno', hypno)
    return np.array([{'WAKE': 'W', 'REM': 'R'}.get(str(x), str(x)) for x in hypno])


def run_yasa_staging(raw, eeg_ch, eog_ch, emg_ch, *, sleep_stages, ref_ch=None, epoch_len=30):
    """
    Runs YASA's SleepStaging on a single EEG channel and compares the
    prediction against the expert (manual) hypnogram.

    The expert hypnogram is read from the annotations of `raw`, and the crop to
    the scored portion of the night is done here. Deliberately, this function
    does not accept a list of labels: labels without onsets cannot be aligned.

    Parameters
    ----------
    raw : mne.io.Raw
        EEG raw object with one annotation per scored epoch. Pass the whole
        recording; it is not modified.
    eeg_ch, eog_ch, emg_ch : str (eog_ch and emg_ch can be None)
        channels passed to yasa.SleepStaging, see `select_staging_montage`
    sleep_stages : list of str
        the full set of possible stage labels, e.g. ['W', 'N1', 'N2', 'N3', 'R']
    ref_ch : str or None
        channel (or 'average') to re-reference EEG to before staging
    epoch_len : float
        epoch length in seconds; YASA only supports 30

    Returns
    -------
    table : pandas.DataFrame
        one row per scored expert epoch. Columns: 'Onset' (s from the start of
        `raw`), 'Human', 'Predicted', 'Confidence', plus one probability column
        per stage. Use 'Onset' as the time axis in any plot: rows are not
        necessarily contiguous in time.
    acc : float
        balanced accuracy of predicted vs. expert hypnogram
    kappa : float
        Cohen's kappa of predicted vs. expert hypnogram
    cm : np.ndarray
        normalized confusion matrix (labels ordered as `sleep_stages`)
    """
    if epoch_len != 30:
        raise ValueError("YASA stages 30-s epochs; `epoch_len` must be 30.")

    expert, onsets = get_scored_epochs(raw, sleep_stages)
    rec_end = raw.n_times / raw.info['sfreq']

    # Without this crop, predicted epoch 0 is the start of the recording
    # instead of the start of the scored portion.
    staging_raw, t_start = crop_to_scored_portion(raw, onsets, epoch_len)
    staging_raw.load_data(verbose=False)
    if ref_ch:
        ref = ref_ch if ref_ch == 'average' else [ref_ch]
        staging_raw.set_eeg_reference(ref_channels=ref, verbose='error')

    sls = yasa.SleepStaging(staging_raw, eeg_name=eeg_ch, eog_name=eog_ch, emg_name=emg_ch)
    pred = _as_labels(sls.predict())
    proba = sls.predict_proba().rename(columns={'WAKE': 'W', 'REM': 'R'}).reset_index(drop=True)

    # Match by time. Do not replace by truncation to a common length: that
    # hides any difference in origin and breaks on gaps in the scoring.
    valid, idx = match_epochs(onsets, t_start, len(pred), rec_end, epoch_len)
    expert, onsets, pred = expert[valid], onsets[valid], pred[idx]
    proba = proba.iloc[idx].reset_index(drop=True)

    table = pd.concat([
        pd.DataFrame({'Onset': onsets, 'Human': expert, 'Predicted': pred, 'Confidence': proba.max(axis=1)}),
        proba,
    ], axis=1)

    sample_weights = compute_sample_weight(class_weight='balanced', y=expert)
    cm = confusion_matrix(expert, pred, labels=sleep_stages, normalize='true', sample_weight=sample_weights)
    acc = balanced_accuracy_score(expert, pred, sample_weight=sample_weights)
    kappa = cohen_kappa_score(expert, pred, sample_weight=sample_weights)

    return table, acc, kappa, cm
