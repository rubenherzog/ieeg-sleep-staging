#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch single-night sleep staging: for every subject/night .fif already in
PROCESSED_DATA_DIR, extracts catch22 features and trains/evaluates the
leave-one-epoch-out XGBoost classifier via staging.single_night.hypnos_from_epochs.

Adapted from the main loop in WF_sleep_report.ipynb (cell 7) plus the
catch22-staging portion of process_raw_sleep_data (cell 3, lines ~471-500).
The rest of process_raw_sleep_data (spectrogram, bandpower, spindle/slow-wave
detection, MNE HTML report) was intentionally left out - it isn't staging.

Output (same naming convention as the original repo, so existing tooling
that reads these files keeps working):
    <PROCESSED_DATA_DIR>/reports/<subject>_night-<n>_eeg_stages22_hypnodensities.csv
    <PROCESSED_DATA_DIR>/reports/<subject>_night-<n>_eeg_classification_output.npz
    <PROCESSED_DATA_DIR>/reports/<subject>_night-<n>_eeg_feats_and_hypno.npz

Usage
-----
    python scripts/02_single_night_staging.py
"""
import os

import mne
import numpy as np

import config
from loaders.fif_local import list_eeg_fif_files
from staging.single_night import hypnos_from_epochs

subs_list = np.loadtxt(config.SUBJECT_LIST_PATH, dtype=str, ndmin=1)
nsubs = len(subs_list)

reports_dir = os.path.join(config.PROCESSED_DATA_DIR, "reports")
os.makedirs(reports_dir, exist_ok=True)

failed_files = []

for s in range(nsubs):
    sub_files = list_eeg_fif_files(config.PROCESSED_DATA_DIR, subs_list[s])

    for n, file_name in enumerate(sub_files):
        sub_id = file_name.split('.')[0]
        report_prefix = os.path.join(reports_dir, sub_id + '_')

        try:
            raw = mne.io.read_raw_fif(os.path.join(config.PROCESSED_DATA_DIR, file_name))

            sub_raw = raw.copy().pick_types(eeg=True, eog=True, emg=True, verbose='error')
            sub_raw.load_data(verbose='error')
            sub_raw = sub_raw.filter(l_freq=config.EEG_F_LO, h_freq=config.EEG_F_HI, verbose='error')

            # Building epochs from the hypnogram annotations embedded in the .fif.
            # Each label is cut at its own onset, so data and labels stay aligned. The
            # saved `hypno` is positional (no onsets): do not plot it against the full
            # recording, use staging.alignment.get_scored_epochs (see staging/alignment.py).
            annot = raw.annotations
            valid_ids = [i for i, desc in enumerate(annot.description) if desc in config.SLEEP_STAGES]
            hypnogram = np.array(annot.description)[valid_ids]
            onsets = annot.onset[valid_ids]

            sfreq = sub_raw.info['sfreq']
            ep_events = np.vstack((
                (onsets * sfreq).astype(int),
                np.zeros(len(onsets), dtype=int),
                np.arange(len(onsets)),
            )).T

            epochs = mne.Epochs(sub_raw, ep_events, tmin=0, tmax=(config.EPOCH_LEN_SEC - 1 / sfreq),
                                 baseline=None, detrend=None, verbose='error')
            this_data = epochs.get_data(verbose='error')

            drop_log = epochs.drop_log
            kept = np.array([len(x) == 0 for x in drop_log])
            hypnogram = hypnogram[kept]

            ch_names = sub_raw.ch_names

            df22, cm22, acc22, kappa22 = hypnos_from_epochs(
                this_data, list(hypnogram), config.SLEEP_STAGES, ch_names,
                pc_thr=None, pathtosave=report_prefix[:-1], ncpus=4
            )
            print(f"{sub_id}: BAcc={acc22:.3f} Kappa={kappa22:.3f}")

        except Exception as e:
            failed_files.append(file_name)
            print(f"Error processing file {file_name}: {e}")
            continue

if failed_files:
    with open(os.path.join(reports_dir, 'failed_files.txt'), 'w') as f:
        f.write("\n".join(failed_files))
    print(f"{len(failed_files)} files failed, see {reports_dir}/failed_files.txt")
