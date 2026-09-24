#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch YASA sleep staging: for every subject/night .fif in PROCESSED_DATA_DIR,
runs staging.yasa_staging.run_yasa_staging as a baseline/comparison against
the catch22+XGBoost pipeline, and (if the catch22 results already exist from
scripts/02_single_night_staging.py) builds a side-by-side metrics table with
staging.metrics.

Adapted from the YASA-staging block of process_raw_sleep_data in
WF_sleep_report.ipynb (cell 3) and the comparison loop at the end of
WF_cross_night_staging.py (lines ~451-616).

Output (same naming convention as the original repo):
    <PROCESSED_DATA_DIR>/reports/<subject>_night-<n>_eeg_yasa_automated_scoring_<channel>.csv

Usage
-----
    python scripts/04_yasa_staging.py
"""
import os

import mne
import numpy as np
import pandas as pd

import config
from loaders.fif_local import list_eeg_fif_files
from staging.yasa_staging import run_yasa_staging
from staging.metrics import process_files, DEFAULT_METRICS_COLUMNS

subs_list = np.loadtxt(config.SUBJECT_LIST_PATH, dtype=str)
nsubs = len(subs_list)

reports_dir = os.path.join(config.PROCESSED_DATA_DIR, "reports")
os.makedirs(reports_dir, exist_ok=True)

stage_mapping = {label: idx for idx, label in enumerate(config.SLEEP_STAGES)}
columns_to_consider = [f'P({stage})' for stage in config.SLEEP_STAGES]

for s in range(nsubs):
    sub_files = list_eeg_fif_files(config.PROCESSED_DATA_DIR, subs_list[s])

    for n, file_name in enumerate(sub_files):
        sub_id = file_name.split('.')[0]
        raw = mne.io.read_raw_fif(os.path.join(config.PROCESSED_DATA_DIR, file_name))

        annot = raw.annotations
        valid_ids = [i for i, desc in enumerate(annot.description) if desc in config.SLEEP_STAGES]
        expert_hypno = np.array(annot.description)[valid_ids]

        # EEG channels present in this recording that YASA can stage on;
        # EOG/EMG channel names follow the project's convention (see README).
        eeg_chs = [ch for ch in raw.ch_names if mne.io.pick.channel_type(raw.info, raw.ch_names.index(ch)) == 'eeg']
        eog_ch = next((ch for ch in raw.ch_names if 'E1' in ch or 'E2' in ch), None)
        emg_ch = next((ch for ch in raw.ch_names if 'EMG' in ch), None)

        for eeg_ch in eeg_chs:
            table, acc, kappa, cm = run_yasa_staging(
                raw, eeg_ch, eog_ch, emg_ch, expert_hypno, config.SLEEP_STAGES
            )
            out_path = os.path.join(reports_dir, f"{sub_id}_yasa_automated_scoring_{eeg_ch}.csv")
            table.to_csv(out_path, index=False)
            print(f"{sub_id} [{eeg_ch}]: BAcc={acc:.3f} Kappa={kappa:.3f}")

# Optional: build a comparison table across YASA and catch22 results already on disk.
file_in_fold = os.listdir(reports_dir)
all_rows = []
for s in range(nsubs):
    sub_files = list_eeg_fif_files(config.PROCESSED_DATA_DIR, subs_list[s])
    for n in range(len(sub_files)):
        all_rows.extend(process_files(subs_list, s, n, file_in_fold, reports_dir, stage_mapping, columns_to_consider))

if all_rows:
    comparison_df = pd.DataFrame(all_rows, columns=DEFAULT_METRICS_COLUMNS)
    comparison_df.to_csv(os.path.join(reports_dir, 'staging_methods_comparison.csv'), index=False)
    print(f"Comparison table saved to {reports_dir}/staging_methods_comparison.csv")
