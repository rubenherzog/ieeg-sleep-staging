#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch cross-night sleep staging: for every subject with multiple nights
already staged by scripts/02_single_night_staging.py, trains on one night
and tests on the rest (with Bayesian hyperparameter search), using
staging.cross_night_simple.cross_night_prediction_hyperpar_opt.

Adapted from the main loop of WF_cross_night_staging.py (lines 242-320).
The final block of that script (loading YASA CSVs and comparing against
them) was moved to scripts/04_yasa_staging.py to keep this script focused
on one thing.

To use the calibrated cross-night variant instead
(staging.cross_night_calibrated.optimize_and_calibrate_night), see the
commented-out alternative at the bottom of the main loop.

Usage
-----
    python scripts/03_cross_night_staging.py
"""
import os

import numpy as np

import config
from staging.cross_night_simple import cross_night_prediction_hyperpar_opt
# from staging.cross_night_calibrated import optimize_and_calibrate_night

subs_list = np.loadtxt(config.SUBJECT_LIST_PATH, dtype=str, ndmin=1)
reports_dir = os.path.join(config.PROCESSED_DATA_DIR, "reports")

stage_mapping = {label: idx for idx, label in enumerate(config.SLEEP_STAGES)}
ncpus = 10
niter = 50

for sub_name in subs_list:
    sub_files = [f for f in os.listdir(config.PROCESSED_DATA_DIR) if sub_name in f and f.endswith('_eeg.fif')]
    nnights = len(sub_files)
    if nnights < 2:
        print(f"{sub_name}: fewer than 2 nights available, skipping cross-night staging")
        continue

    this_feats = list()
    this_hypnos = list()

    for n in range(nnights):
        sub_night_name = f"{sub_name}_night-{n}"
        feats_file = os.path.join(reports_dir, f"{sub_night_name}_eeg_feats_and_hypno.npz")
        night_feats = np.load(feats_file, allow_pickle=True)
        this_feats.append(night_feats['feats'])
        this_hypnos.append(night_feats['hypno'])

    this_acc, this_kappa, this_cms = cross_night_prediction_hyperpar_opt(
        this_hypnos, this_feats, n_iter=niter, n_jobs=ncpus, stage_mapping=stage_mapping
    )

    # Calibrated alternative (staging/cross_night_calibrated.py) - combines all
    # nights with StratifiedGroupKFold instead of training on a single night:
    #
    # this_acc, this_kappa, this_cms, calibrated_model = optimize_and_calibrate_night(
    #     this_hypnos, this_feats, stage_mapping=stage_mapping, n_iter=niter, n_jobs=ncpus
    # )

    np.savez(os.path.join(reports_dir, f"{sub_name}_cross_night_prediction_hyperparopt.npz"),
             acc=this_acc, kappa=this_kappa, cm=this_cms, files=sub_files)
    print(f"{sub_name}: mean BAcc={np.mean(this_acc):.3f} mean Kappa={np.mean(this_kappa):.3f}")
