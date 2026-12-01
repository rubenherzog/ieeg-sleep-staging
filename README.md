# ieeg-sleep-staging

Automatic sleep staging from scalp EEG, using three methods:

1. **Single-night staging** — catch22 features + XGBoost, leave-one-epoch-out
   cross-validation within the same night, calibrated probabilities.
2. **Cross-night staging** — trains on one or more nights, tests on the rest
   of the same subject. Two variants: a simple one (train on 1 night, test
   on the rest, with Bayesian hyperparameter search) and a calibrated one
   (pools all nights with grouped cross-validation, then calibrates the
   final model).
3. **YASA staging** — [YASA](https://raphaelvallat.com/yasa/)'s pre-trained
   `SleepStaging` model, used as a baseline/comparison against the two
   methods above.

This repo is a focused extraction from a larger research codebase
(intracranial EEG + epilepsy sleep study). It intentionally contains **only**
the surface-EEG sleep-staging pipeline: no intracranial/macro analysis, no
cross-electrode decoding, no spike/microelectrode work. Every function here
was migrated with minimal changes from working, previously-used code — the
goal was to make it reusable and self-contained, not to redesign it.

---

## Installation

```bash
pip install -r requirements.txt
cp config.example.py config.py
```

Edit `config.py` with your own paths (raw-data location on your cluster,
where processed `.fif`/feature files should live, your subject list). See
`subject_list.example.txt` for the expected format (one subject id per
line, `pat_XXXXX_YYYY` convention).

`config.py` is gitignored — it's meant to hold machine-specific paths and
should never be committed.

---

## Repository layout

```
loaders/
    neuralynx_raw.py   # read raw Neuralynx recordings (from a cluster/network mount)
    fif_local.py        # read already-processed .fif files from local disk
staging/
    catch22_features.py       # catch22 feature extraction (from epochs, channels, or an mne.Raw)
    single_night.py           # single-night staging: catch22 + XGBoost, leave-one-epoch-out
    cross_night_simple.py     # cross-night staging: train on 1 night, test on the rest
    cross_night_calibrated.py # cross-night staging: all nights pooled + calibration
    alignment.py              # expert/automatic hypnogram alignment rules (read first)
    yasa_staging.py           # staging with YASA's SleepStaging, as a baseline
    metrics.py                 # aggregates staging results already saved to disk
    generic_cv.py               # generic (non-staging-specific) CV utilities, kept for completeness
scripts/
    01_load_from_cluster.py     # raw Neuralynx -> data/<subject>_night-N_eeg.fif
    02_single_night_staging.py  # .fif -> catch22 features + single-night model + metrics
    03_cross_night_staging.py   # cross-night staging over already-staged nights
    04_yasa_staging.py          # YASA staging + comparison table vs. catch22
notebooks/
    quickstart_single_subject.ipynb   # minimal end-to-end walkthrough, one subject/night
tests/
    test_metrics_smoke.py       # smoke tests with synthetic data (no real EEG needed)
```

Run the scripts in order (01 → 04); each one assumes the previous step's
output already exists on disk.

---

## Data format

### Raw data (input to `scripts/01_load_from_cluster.py`)

Neuralynx recordings, one folder per recording session, with an `Events.mrk`
file (manual hypnogram + event markers) and one `.ncs` file per channel:

```
<RAW_DATA_ROOT>/<subject>/eeg/<session_folder>/
    ├── Events.mrk
    └── <prefix>_<channel>.ncs
```

Channel naming convention: a surface EEG channel's name has no underscore
(`Fp1`, `C3`, `EMG1`, ...); intracranial/macro channels have one (`F2m_6`);
microelectrode channels start with `m`. `loaders/neuralynx_raw.py` uses this
convention to separate EEG from everything else — only EEG channels are
loaded by `scripts/01_load_from_cluster.py`.

### Processed `.fif` (input to scripts 02-04)

One file per subject/night: `<subject>_night-<n>_eeg.fif`, an MNE `Raw`
object with the manual hypnogram embedded as annotations (one annotation
per 30s epoch, described by the stage label: `W`, `N1`, `N2`, `N3`, `R`).

### Hypnogram alignment (read before comparing or plotting)

The expert hypnogram starts at the first scored epoch; an automatic stager
starts at sample 0 of the recording. The difference varies per night, and the
scoring can contain gaps. Always align by time, using the annotation onsets:

- `staging.alignment.get_scored_epochs(raw, stages)` returns labels **and**
  onsets. Do not use labels without their onsets.
- `run_yasa_staging` takes the whole recording, reads the labels from its
  annotations, crops to the scored portion and matches epochs by time.
- In `*_yasa_automated_scoring_*.csv`, plot against the `Onset` column (seconds
  from the start of the `.fif`), not against the row number.
- For any other stager (e.g. GSSC) run on the full recording, use
  `staging.alignment.match_epochs(onsets, 0, len(pred), rec_end)`.

### catch22 feature files (`*_feats_and_hypno.npz`)

Saved by `staging.single_night.hypnos_from_epochs`. Confirmed shapes from
real data in the original repo:

| key | shape | dtype | contents |
|---|---|---|---|
| `feats` | `(n_channels * 22, n_epochs)` | `float64` | catch22 features, e.g. `(308, n_epochs)` for 14 channels |
| `hypno` | `(n_epochs,)` | `<U12` | stage label per epoch (`'W'`, `'N1'`, `'N2'`, `'N3'`, `'R'`) |
| `ch_names` | `(n_channels,)` | `<U4` | channel names used |

### Cross-night result files (`*_cross_night_prediction_hyperparopt.npz`)

| key | shape | dtype | contents |
|---|---|---|---|
| `acc` | `(n_nights,)` or scalar | `float64` | balanced accuracy per split |
| `kappa` | `(n_nights,)` or scalar | `float64` | Cohen's kappa per split |
| `cm` | `(n_stages, n_stages[, n_nights])` | `float64` | normalized confusion matrix |
| `files` | variable | `<U..` | source `.fif` file names |

A file also containing `best_estimator` stores a **pickled model** (requires
`allow_pickle=True` when loading, and matching `scikit-learn`/`xgboost`
versions to deserialize it correctly).

---

## Known quirks (inherited from the original codebase)

- **Historical unit-scaling bug**: an earlier version of the Neuralynx loader
  had a signal-scaling issue (documented as a "×10" discrepancy in the
  original repo's notes). It is **already fixed** in `mne_from_neuralyn`
  (conversion factor `1e-6`, µV → V) — this note exists only so that if you
  ever see a signal amplitude that looks off by an order of magnitude while
  debugging, this is the first place to check.
- **No pinned dependency versions**: `requirements.txt` lists package names
  without version constraints, matching the original codebase (which also
  had none). If something breaks after a `pip install`, a version mismatch
  is the most likely cause — check `mne`, `xgboost`, and `scikit-learn`
  first, since their APIs change most often.
- **BayesSearchCV retries**: the cross-night functions in
  `staging/cross_night_simple.py` and `staging/cross_night_calibrated.py`
  retry Bayesian hyperparameter search up to 5-10 times before falling back
  to a default XGBoost classifier. This is intentional (inherited from the
  original code) — Bayesian optimization workers can fail intermittently,
  and the retry logic was already battle-tested there.

---

## Which cross-night variant should I use?

- **`cross_night_simple.cross_night_prediction_hyperpar_opt`** — trains on a
  single night, tests on the rest. Simpler, faster, one model per split.
  Good default if you have several nights and want a quick per-night
  generalization estimate.
- **`cross_night_calibrated.optimize_and_calibrate_night`** — pools *all*
  nights together with grouped, stratified cross-validation (no night
  straddles a train/test split), and calibrates the final model's output
  probabilities. More robust, but more expensive to run. Prefer this one if
  you need well-calibrated probabilities (e.g. for downstream hypnodensity
  analysis) rather than just point predictions.

Both are included and documented in their own modules rather than picking
one — see `scripts/03_cross_night_staging.py` for both call patterns (one
active, one commented out as the alternative).
