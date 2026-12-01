#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alignment between the expert hypnogram and automatic staging output.

READ THIS BEFORE COMPARING OR PLOTTING TWO HYPNOGRAMS
-----------------------------------------------------
The expert hypnogram and an automatic stager do NOT share a time origin:

- expert epoch 0 starts at the first *scored* epoch, which can be minutes or
  hours after the start of the recording, and differs from night to night;
- YASA (and GSSC, or any stager that receives a Raw) epoch 0 starts at sample
  0 of the Raw it was given.

The expert labels can also have gaps (unscored epochs, breaks between
sessions) and their onsets do not need to fall on a common 30-s grid.

Therefore:
1. Never pair a list of labels with predictions by position (`expert[i]` vs
   `pred[i]`), and never truncate one to the length of the other.
2. Never separate labels from their onsets. Take both from `get_scored_epochs`.
3. Plot expert labels at their onsets, not at `30 * np.arange(n)`.

`staging.yasa_staging.run_yasa_staging` applies these rules internally.
"""
import mne
import numpy as np


def get_scored_epochs(raw, sleep_stages):
    """
    Expert labels and their onsets, from the annotations embedded in `raw`.

    Parameters
    ----------
    raw : mne.io.Raw
    sleep_stages : list of str
        valid stage labels; any other annotation is ignored

    Returns
    -------
    labels : np.ndarray of str, shape (n_epochs,)
    onsets : np.ndarray of float, shape (n_epochs,)
        seconds from the first sample of `raw` (same origin as `raw.times`)
    """
    event_id = {stage: i for i, stage in enumerate(sleep_stages)
                if stage in raw.annotations.description}
    if not event_id:
        raise ValueError("No sleep stages found in the annotations of `raw`.")

    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose='error')
    # Event samples include first_samp; subtracting it keeps onsets valid on a
    # Raw that was already cropped.
    onsets = (events[:, 0] - raw.first_samp) / raw.info['sfreq']
    labels = np.array(sleep_stages)[events[:, 2]]
    return labels, onsets


def crop_to_scored_portion(raw, onsets, epoch_len=30):
    """
    Crops a copy of `raw` to the scored portion of the night.

    The crop start is the first scored onset, moved back by less than one
    epoch when that makes the stager's 30-s grid fall closer to the expert
    onsets (sessions of one night can start at different phases of the grid).

    Returns
    -------
    cropped : mne.io.Raw
    t_start : float
        time of sample 0 of `cropped`, in seconds from the start of `raw`.
        Required to map the stager's epochs back to expert onsets.
    """
    sfreq = raw.info['sfreq']
    rec_end = raw.n_times / sfreq

    def mean_residual(t0):
        x = (onsets - t0) / epoch_len
        return np.mean(np.abs(x - np.rint(x)))

    first = float(onsets.min())
    phases = np.unique(np.round(onsets % epoch_len, 1))
    candidates = [first - ((first - p) % epoch_len) for p in phases]
    candidates = [first] + [t for t in candidates if t >= 0]
    t_start = int(min(candidates, key=mean_residual) * sfreq) / sfreq

    # One spare epoch at the end, so the last scored epoch is always complete
    # on the stager's grid (unless the recording ends before).
    t_stop = min(float(onsets.max()) + 2 * epoch_len, rec_end)
    cropped = raw.copy().crop(tmin=t_start, tmax=t_stop - 1 / sfreq)
    return cropped, t_start


def match_epochs(onsets, t_start, n_pred, rec_end, epoch_len=30):
    """
    For each expert epoch, index of the predicted epoch that overlaps it most.

    Matching is done by time. The two grids differ by at most half an epoch.

    Parameters
    ----------
    onsets : np.ndarray
        expert onsets (s), same origin as `rec_end` and `t_start`
    t_start : float
        onset (s) of predicted epoch 0
    n_pred : int
        number of predicted epochs
    rec_end : float
        end of the recording (s)

    Returns
    -------
    valid : np.ndarray of bool, shape (n_expert,)
        False for expert epochs without complete data or without prediction;
        these must be excluded from every metric
    idx : np.ndarray of int, shape (valid.sum(),)
        predicted-epoch index of each valid expert epoch
    """
    idx = np.rint((onsets - t_start) / epoch_len).astype(int)
    valid = (idx >= 0) & (idx < n_pred) & (onsets + epoch_len <= rec_end + 0.01)  # tolerance: sample rounding
    return valid, idx[valid]
