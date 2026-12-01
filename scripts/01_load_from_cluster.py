#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch-loads raw Neuralynx surface-EEG recordings for a list of subjects and
saves one .fif per night to PROCESSED_DATA_DIR.

Adapted from load_neuralyx_save_mne.py: only the surface-EEG block was kept
(the original script also had a second block for macroelectrodes/sEEG,
which is out of scope here). Hardcoded paths were replaced by config.py.

Usage
-----
    python scripts/01_load_from_cluster.py
"""
import os
import time

import numpy as np

import config
from loaders.neuralynx_raw import discover_nights, ieeg_read_channel_list, mne_from_neuralyn

subs_list = np.loadtxt(config.SUBJECT_LIST_PATH, dtype=str, ndmin=1)
nsubs = len(subs_list)

for s in range(nsubs):
    sub_fold = config.RAW_DATA_ROOT + subs_list[s] + '/eeg/'
    sel_nights_fold, sel_night_hypnos = discover_nights(sub_fold)
    nnights = len(sel_nights_fold)

    # Channel list is assumed stable across nights; read it once from the first night's first session.
    _, _, this_eeg_chan, _, _ = ieeg_read_channel_list(sub_fold + sel_nights_fold[0][0])

    for n in range(nnights):
        out_path = os.path.join(config.PROCESSED_DATA_DIR, f"{subs_list[s]}_night-{n}_eeg.fif")
        if os.path.isfile(out_path):
            print(f"{out_path} already exists, skipping")
            continue

        global_time = time.time()
        eeg_raw, ep_stages, ep_times = mne_from_neuralyn(
            sub_fold,
            sel_nights_fold[n],
            this_eeg_chan,
            hypno_dict_list=sel_night_hypnos[n],
            sr=config.EEG_SAMPLE_RATE,
            f_lo=config.EEG_F_LO,
            f_hi=config.EEG_F_HI,
            dsamp=config.EEG_DOWNSAMPLE,
            ep_len=config.EPOCH_LEN_SEC,
        )
        eeg_raw.save(out_path, overwrite=True)
        print(f"{subs_list[s]} night #{n} loaded and saved in {time.time() - global_time:.1f}s")
