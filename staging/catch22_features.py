#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
catch22 feature extraction for epoched EEG data.

get_catch22_from_epochs / get_catch22_from_channels are migrated as-is from
codes_for_macro/catch_stages.py (the most evolved of the three copies found
in the original repo). extract_catch22_features_from_raw is migrated as-is
from Anthony_files/WF_wake_prob_v2.ipynb: it wraps epoching + feature
extraction directly from an mne.io.Raw with sleep-stage annotations, and is
reused by both the single-night and cross-night-calibrated pipelines.
"""
import time
import numpy as np
import mne
from joblib import delayed, Parallel
import pycatch22


def get_catch22_from_epochs(data, ncpus=4):
    """
    Runs catch22 for each channel on epoched data and returns a matrix
    with all the features for each channel and epoch

    Parameters
    ----------
    data : nepochs x nchan x nsamps array with epoched data
    ncpus : number of cpus to run in parallel

    Returns
    -------
    feat_mat : (nchan x nfeats) x nepochs array with the features per epoch
    """
    nfeats = 22
    nepochs, nchan, nsamps = np.shape(data)
    feat_mat = np.zeros((nchan, nfeats, nepochs))
    start = time.time()
    for c in range(nchan):
        aux_out = Parallel(n_jobs=ncpus)(
            delayed(pycatch22.catch22_all)(
                data[e, c, :]) for e in range(nepochs))
        feat_mat[c, :, :] = np.array([np.array(a["values"]) for a in aux_out]).T

    feat_mat_rs = np.reshape(feat_mat, [nchan * nfeats, nepochs])
    print('catch 22 in ' + "{:.2f}".format(time.time() - start) + ' s')

    return feat_mat_rs


def get_catch22_from_channels(data, ncpus=4):
    """
    Runs catch22 for each channel on a single window (no epoch dimension)
    and returns a matrix with the features per channel.

    Parameters
    ----------
    data : nchan x nsamps array
    ncpus : number of cpus to run in parallel

    Returns
    -------
    feat_mat : nfeats x nchan array with the features
    """
    nfeats = 22
    nchan, nsamps = np.shape(data)
    start = time.time()
    aux_out = Parallel(n_jobs=ncpus)(
        delayed(pycatch22.catch22_all)(
            data[c, :]) for c in range(nchan))
    feat_mat = np.array([np.array(a["values"]) for a in aux_out]).T

    print('catch 22 in ' + "{:.2f}".format(time.time() - start) + ' s')

    return feat_mat


def extract_catch22_features_from_raw(
    raw,
    sampling_rate,
    epoch_len_sec,
    f_low,
    f_high,
    valid_stages=None,
    n_cpus=1
):
    """
    Extract Catch22 features from an MNE Raw object by:
      1) Selecting annotation labels that match valid sleep stages.
      2) Cropping, filtering, and epoching the data.
      3) Computing the Catch22 features from each retained epoch.

    Parameters
    ----------
    raw : mne.io.Raw
        MNE Raw object containing EEG (and possibly EOG, EMG, sEEG) data.
        Must have annotations that include sleep stages.
    sampling_rate : float
        The original sampling frequency (Hz) of 'raw'.
    epoch_len_sec : float
        Epoch length in seconds (e.g., 30).
    f_low : float
        Lower cutoff for band-pass filtering (Hz), e.g. 0.1.
    f_high : float
        Upper cutoff for band-pass filtering (Hz), e.g. 45.
    valid_stages : list of str, optional
        Annotation labels corresponding to valid stages
        (default: ['W', 'N1', 'N2', 'N3', 'R']).
    n_cpus : int, optional
        Number of CPUs for parallel feature extraction (default: 1).

    Returns
    -------
    catch22_features : np.ndarray
        Catch22 features for each retained epoch (see get_catch22_from_epochs).
    retained_stages : np.ndarray of str
        The sleep-stage labels for the epochs that were retained.
    """
    if valid_stages is None:
        valid_stages = ['W', 'N1', 'N2', 'N3', 'R']

    # -------------------------
    # 1) Collect stage annotations
    # -------------------------
    annot_desc = raw.annotations.description
    annot_onset = raw.annotations.onset

    stage_indices = [idx for idx, desc in enumerate(annot_desc) if desc in valid_stages]
    if len(stage_indices) == 0:
        raise ValueError("No valid sleep-stage annotations found in 'raw'.")

    all_stages = annot_desc[stage_indices]
    all_onsets_sec = annot_onset[stage_indices]

    # Determine start/end sample indices for epoching
    start_sample = int(all_onsets_sec[0] * sampling_rate)
    # 2 additional epochs after the last annotation, or end of data
    proposed_end = int((all_onsets_sec[-1] + 2 * epoch_len_sec) * sampling_rate)
    actual_end = min(proposed_end, int(raw.times[-1] * sampling_rate))

    # If the data ends earlier than proposed, truncate the annotation list
    if actual_end < proposed_end:
        last_valid_idx = max(
            i for i, onset in enumerate(all_onsets_sec)
            if onset <= raw.times[-1]
        )
        all_stages = all_stages[:last_valid_idx]
        all_onsets_sec = all_onsets_sec[:last_valid_idx]

    # -------------------------
    # 2) Copy, crop, and filter
    # -------------------------
    processed_raw = raw.copy().pick_types(eeg=True, eog=True, emg=True, seeg=True, verbose='error')
    processed_raw.load_data(verbose='error')
    processed_raw.crop(tmin=start_sample / sampling_rate, tmax=(actual_end - 1) / sampling_rate)
    processed_raw.filter(l_freq=f_low, h_freq=f_high, verbose='error')

    # -------------------------
    # 3) Create epochs
    # -------------------------
    n_stages = len(all_stages)
    events = np.column_stack((
        (all_onsets_sec * sampling_rate).astype(int),
        np.zeros(n_stages, dtype=int),
        np.arange(n_stages, dtype=int)
    ))

    epochs = mne.Epochs(
        processed_raw,
        events=events,
        tmin=0,
        tmax=epoch_len_sec - (1 / sampling_rate),
        baseline=None,
        detrend=None,
        verbose='error'
    )

    # Figure out which epochs correspond to valid stages
    valid_mask = [i for i, stg in enumerate(all_stages) if stg in valid_stages]
    invalid_mask = np.setdiff1d(np.arange(n_stages), valid_mask)

    # Drop invalid epochs using MNE's drop_log
    drop_flags = np.array([len(x) != 0 for x in epochs.drop_log])
    drop_flags[invalid_mask] = True
    epochs.drop(drop_flags)

    retained_stages = np.array(all_stages)[~drop_flags]

    # -------------------------
    # 4) Extract data & compute features
    # -------------------------
    epoch_data = epochs.get_data(verbose='error')
    catch22_features = get_catch22_from_epochs(epoch_data, ncpus=n_cpus)

    return catch22_features, retained_stages
