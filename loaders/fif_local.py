#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions to load already-processed EEG .fif files from local disk.

These are new: in the original repo the same `mne.io.read_raw_fif(...)` call
plus filename construction was repeated inline (without a shared function)
in several scripts (WF_check_epochs.py, WF_cross_night_staging.py,
workflow_iEEG_staging.py, WF_sleep_report.ipynb). This module just
encapsulates that pattern; no new loading logic was introduced.

Expected naming convention (as produced by loaders/neuralynx_raw.py +
scripts/01_load_from_cluster.py): "<subject>_night-<n>_eeg.fif"
"""
import os
import mne


def load_eeg_fif(data_dir, subject, night, preload=True):
    """
    Loads a single subject/night surface-EEG .fif file.

    Parameters
    ----------
    data_dir : str
        directory containing the .fif files (e.g. config.PROCESSED_DATA_DIR)
    subject : str
        subject id, e.g. "pat_02619_1078"
    night : int
        night index (0-based)
    preload : bool
        passed to mne.io.read_raw_fif

    Returns
    -------
    raw : mne.io.Raw
    """
    path = os.path.join(data_dir, f"{subject}_night-{night}_eeg.fif")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found")
    return mne.io.read_raw_fif(path, preload=preload)


def list_eeg_fif_files(data_dir, subject):
    """
    Lists the surface-EEG .fif files available for a subject, sorted by name.

    Parameters
    ----------
    data_dir : str
        directory containing the .fif files
    subject : str
        subject id, e.g. "pat_02619_1078"

    Returns
    -------
    files : list of str
        file names (not full paths) matching "<subject>_night-*_eeg.fif"
    """
    files = [f for f in os.listdir(data_dir) if f.startswith(subject) and f.endswith('_eeg.fif')]
    return sorted(files)
