#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions to read and load EEG (surface) data from raw Neuralynx recordings.

Migrated from epiloc_read_functions.py (Anthony_files version, which adds EGG
channel recognition on top of the original). Only the functions needed for
surface EEG are included here: the LF/HF split variants used for
micro-electrode spike work were intentionally left out.

`discover_nights` is new: it consolidates a pattern that was duplicated
across several scripts in the original repo (load_neuralyx_save_mne.py,
example_loading_neuralynx.py, etc.) to group session folders with a valid
hypnogram into "nights".

Original author: ruben.herzog
"""
import mne
import numpy as np
from os import listdir
import os
import re
from neo.io import NeuralynxIO
from joblib import Parallel, delayed
import time
from scipy.signal import resample_poly


def ieeg_read_channel_list(folder_path):
    """
    Reads files on 'folder_path' and returns the file list, the electrode names and
    electrode names segmented by eeg, micro and macro electrodes

    Parameters
    ----------
    folder_path : string with the path to the txt and ncs files

    Returns
    -------
    files_list: list
        list with the name of each file
    channel_list : list
        list with the name of each channel on files_list
    eeg_chan_list : list
        list with the name of each EEG channel on files_list
    micro_chan_list : list
        list with the name of each microelectrode  channel on files_list
    macro_chan_list : list
        list with the name of each macroelectrode channel on files_list
    """
    files_list = listdir(folder_path)
    # ------------------- Reading all files in folder
    parts = [x.split('_') for x in files_list]
    channel_list = ['_'.join(x[3:]) for x in parts]  # channel are encoded after the third underscore
    parts = [x.split('.') for x in channel_list]
    channel_list = [x[0] for x in parts]
    # removing empty entries
    channel_list = [item for item in channel_list if item and item.strip()]
    # -------------------- Segmenting by channel type
    # Getting EEG channel list
    # EEG has no underscore
    no_eeg_chan_ids = np.array(['_' in x for x in channel_list])
    eeg_chan_list = np.unique(np.array(channel_list)[no_eeg_chan_ids == False]).tolist()
    # Getting micro electrodes
    micro_chan_ids = np.array([x[0] == 'm' in x for x in channel_list])
    micro_chan_list = np.unique(np.array(channel_list)[micro_chan_ids]).tolist()
    # Getting macro electrodes
    macro_chan_list = np.unique(np.array(channel_list)[(no_eeg_chan_ids) & (micro_chan_ids == False)]).tolist()

    return files_list, np.unique(channel_list), eeg_chan_list, micro_chan_list, macro_chan_list


def read_event_mrk(filepath):
    """
    Reads events from .mrk file and generate a dictionary

    Parameters
    ----------
    filepath : string
        path to the .mrk file with events

    Returns
    -------
    events_dict : dict
        dictionary with events info: events is the name of the event, trialnum
        is the time of the trial, syntime is the time of the event
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found")

    with open(filepath, 'r') as f:
        markfile = np.array(f.readlines())

    # Search the name of the events
    # Regular expression to match floating point numbers in events time
    pattern = r'[-+]?\d*\.\d+|\d+'

    classgroupid = markfile[np.where(['CLASSGROUPID:' in x for x in markfile])[0] + 1]
    classgroupid = np.array([item.strip() for item in classgroupid])

    name = markfile[np.where(['NAME:' in x for x in markfile])[0] + 1]
    name = np.array([item.strip() for item in name])

    comment = markfile[np.where(['COMMENT:' in x for x in markfile])[0] + 1]
    comment = np.array([item.strip() for item in comment])

    classid = markfile[np.where(['CLASSID:' in x for x in markfile])[0] + 1]
    classid = np.array([item.strip() for item in classid])

    num_samples = markfile[np.where(['NUMBER OF SAMPLES:' in x for x in markfile])[0] + 1]
    num_samples = np.array([int(item.strip()) for item in num_samples])

    trialnum_id = np.where(['TRIAL NUMBER' in x for x in markfile])[0]  # lines where the trial number and time from sync starts

    # Extracting times of the events
    event_times = list()
    for ev, ev_nsamps in zip(trialnum_id, num_samples):
        event_data = np.zeros((ev_nsamps, 2))
        cont = 1
        for t in range(ev_nsamps):
            events_string = markfile[ev + cont]
            event_data[t, :] = re.findall(pattern, events_string)
            cont = cont + 1

        event_times.append(event_data)

    marker_dict = {
        'events': name,
        'comment': comment,
        'classid': classid,
        'classgroupid': classgroupid,
        'trialnum': [x[:, 0] for x in event_times],
        'synctime': [x[:, 1] for x in event_times],
    }
    return marker_dict


def hypno_from_events(events_dict):
    """
    Parameters
    ----------
    events_dict : dict
        dictionary with events generated by read_event_mrk

    Returns
    -------
    hypno_events : dict
        dictionary with information obtained from the hypnograms
    stage_events : dict
        dictionary with information only related to sleep stages
    """
    stages_strings = ['AWAKE__', 'PHASE_1__', 'PHASE_2__', 'PHASE_3__', 'REM__']
    hyp_string = 'Exported from hypnogram'
    hyp_ev_id = np.where([hyp_string in x for x in events_dict['comment']])[0]

    if len(hyp_ev_id) == 0:
        return
    hyp_ev_name = events_dict['events'][hyp_ev_id]
    hyp_ev_times = [events_dict['synctime'][x] for x in hyp_ev_id]
    # Filtering only relevant information for staging
    stage_ev_ids = np.array([i for i, item in enumerate(hyp_ev_name) if any(stage in item for stage in stages_strings)])
    if len(stage_ev_ids) == 0:
        return
    stages_name = hyp_ev_name[stage_ev_ids]
    stages_time = [hyp_ev_times[x] for x in stage_ev_ids]

    hypno_dict = {'events': hyp_ev_name,
                  'times': hyp_ev_times
                  }
    stage_dict = {'events': stages_name,
                  'times': stages_time}

    return hypno_dict, stage_dict


def read_channel(chan, folder_path, files_list):
    """
    Reads one 'ncs' file corresponding to channel 'chan' inside folder 'folder_path'
    whose name should be inside files_list. Otherwise, returns None

    Parameters
    ----------
    chan : string
        channel name.
    folder_path : string
        path to folder with the files
    files_list : list
        list with the file names inside folder_path

    Returns
    -------
    this_data : nsamps x 1 np.array
        channel data
    s_rate : 1 x 1 np.array
        original sampling rate of channel
    """
    # Checking existence of file for the electrode and creating its path
    chan_in_file_list = np.where(['_' + chan + '.ncs' in x for x in files_list])[0]
    if len(chan_in_file_list) == 0:  # no file for this channel
        print(f'No file for channel {chan}')
        return None
    this_file = os.path.join(folder_path, files_list[chan_in_file_list[0]])
    # Reading data
    reader = NeuralynxIO(dirname=folder_path, include_filenames=this_file)
    neo_block = reader.read()
    this_data = (neo_block[0].segments[0].analogsignals[0].magnitude).astype('float')
    s_rate = reader.get_signal_sampling_rate()

    return this_data, s_rate, this_file


def read_channel_list(channel_list, folder_path, files_list, ncpus=-1):
    """
    Uses joblib parallel for reading a list of channels defined in 'channel_list'
    Returns a list with the channel info and their respective sampling rates

    Parameters
    ----------
    ncpus : int
        number of cpus. if>1 uses paralellization. If ==1, does not use parallel.
    """
    if ncpus > 1:
        chan_output = Parallel(n_jobs=ncpus)(delayed(read_channel)(chan, folder_path, files_list) for chan in channel_list)
    else:
        chan_output = [read_channel(chan, folder_path, files_list) for chan in channel_list]
    channels_data = [x[0] for x in chan_output]
    s_rates = [x[1] for x in chan_output]
    file_names = [x[2] for x in chan_output]

    return channels_data, np.hstack(s_rates), file_names


def get_hypno_times(hypno_dict_list, onset_of_file, ep_len=30):
    """
    Generates the hypnogram and respective times in seconds for the files associated
    with the events info defined in 'hypno_dict_list'. Uses onset_of_file to generate
    a list that spans all the files.

    Parameters
    ----------
    hypno_dict_list : list
        contains the dictionaries with staging info generated by 'hypno_from_events' function
    onset_of_file : np.array
        same length as hypno_dict_list. contains the offset in seconds for each file.
    ep_len : int
        duration of each epoch of the hypnogram

    Returns
    -------
    ep_stages : list
        contains the sleep stage for each epoch. If no staging, then it has None
    ep_times : array
        same length as ep_stages. Contains the start of each epoch.
    """
    stages_strings = ['AWAKE__', 'PHASE_1__', 'PHASE_2__', 'PHASE_3__', 'REM__']
    short_stage_str = ['W', 'N1', 'N2', 'N3', 'R']

    ep_times = list()
    ep_stages = list()
    for h, offset in zip(hypno_dict_list, onset_of_file):
        # Extracting time of first and last epoch
        all_times = np.hstack(h['times'])
        min_ep_time = np.min(all_times)
        max_ep_time = np.max(all_times)
        nepochs = int(np.ceil((max_ep_time - min_ep_time) / ep_len))
        # Creating markers for 30s epochs
        this_ep_times = np.arange(min_ep_time, max_ep_time, ep_len)
        ep_stage = nepochs * [None]

        # Assigning
        for sid, s in enumerate(stages_strings):
            stage_in_dict_id = [index for index, string in enumerate(h['events']) if s in string]
            stage_times = [h['times'][x] for x in stage_in_dict_id]
            if len(stage_times) == 0:
                continue
            start_ids = np.searchsorted(this_ep_times, stage_times[0])
            end_ids = np.searchsorted(this_ep_times, stage_times[1])
            for ini, end in zip(start_ids, end_ids):
                ep_stage[ini:end] = [short_stage_str[sid]] * (end - ini)

        ep_times.append(this_ep_times + offset)  # adding offset of file
        ep_stages.append(ep_stage)

    if len(ep_stages) > 1:
        ep_stages = np.hstack(ep_stages)
        ep_times = np.hstack(ep_times)

    return ep_stages, ep_times


def read_channels_and_folders(basepath, folderspath, chan_list, f_lo=0.1, f_hi=40, dsamp=32):
    """
    Reads one channel at a time specified in 'chan_list' on all the folders
    specified by folderspath. Filters and downsamples data to reduce size.

    Returns
    -------
    output_data : np.array
        N x T, where N is the number of channels and T the number of points in the
        subsampled version of data
    data_size : array
        list with the length of each file in time points
    chan_list : list
        channel names actually kept
    """
    output_data = list()
    this_data_size = list()
    keep_chan = list()
    for cid, chan in enumerate(chan_list):
        this_time = time.time()
        this_chan_data = list()
        data_size = list()
        for f in folderspath:
            this_fold = basepath + f  # first file with valid hypnograms
            this_files_list, _, _, _, _ = ieeg_read_channel_list(this_fold)

            this_chan, s_freq, _ = read_channel(chan, this_fold, this_files_list)
            this_chan_data.append(this_chan)
            data_size.append(len(this_chan))

        keep_chan.append(cid)

        # Concatenates channel data
        this_chan_data = np.squeeze(np.vstack((this_chan_data)))
        # ------------- Filtering -------------
        if (f_lo is None) & (f_hi is None):
            this_chan_filt = this_chan_data.copy()
        else:
            this_chan_filt = mne.filter.filter_data(this_chan_data,
                                                      sfreq=s_freq,
                                                      l_freq=f_lo,
                                                      h_freq=f_hi,
                                                      verbose='Error',
                                                      n_jobs=None)
        # ------------- Downsampling ----------
        this_chan_filt = resample_poly(this_chan_filt, up=1.0, down=dsamp, axis=0)
        final_time = np.round(time.time() - this_time)
        print(f'{chan} loaded, filtered and downsampled in {final_time} seconds')

        output_data.append(this_chan_filt)
        this_data_size.append(np.hstack(data_size))

    output_data = np.vstack((output_data))
    chan_list = [chan_list[c] for c in keep_chan]

    return output_data, this_data_size[0], chan_list


def mne_from_neuralyn(basepath, folderspath, chan_list, hypno_dict_list=[], sr=4096, f_lo=0.1, f_hi=40, dsamp=32, ep_len=30):
    """
    Creates an mne raw object from neuralynx data stored in 'basepath' with data
    stored in the subfolders 'folderspath'. Loads the channels specified in 'chan_list'.
    Then it filters and downsamples data to reduce memory usage.
    If 'hypno_dict_list' is provided, times and stages of the hypnogram will be
    extracted and annotated in the raw object.

    Returns
    -------
    raw : mne object
        mne object with the data
    ep_stages : list
        contains the sleep stage for each epoch. If no staging, then it has None
    ep_times : array
        same length as ep_stages. Contains the start of each epoch.
    """
    new_sr = sr / dsamp  # new sampling rate after downsampling

    # Reading data
    data, data_size, new_chan_list = read_channels_and_folders(basepath, folderspath, chan_list, f_lo=f_lo, f_hi=f_hi, dsamp=dsamp)

    # Creating mne raw object
    info = mne.create_info(ch_names=new_chan_list, sfreq=new_sr)
    raw = mne.io.RawArray(data, info)
    # Setting channel types and units
    emg_chan = [any(c.isdigit() for c in entry[entry.index('EMG') + 3:]) if 'EMG' in entry and entry[entry.index('EMG') + 3].isdigit() else False for entry in new_chan_list]
    eog_chan = [any(c.isdigit() for c in entry[entry.index('E') + 1:]) if 'E' in entry and entry[entry.index('E') + 1].isdigit() else False for entry in new_chan_list]
    ecg_chan = [any(c.isdigit() for c in entry[entry.index('ECG') + 3:]) if 'ECG' in entry and entry[entry.index('ECG') + 3].isdigit() else False for entry in new_chan_list]
    egg_chan = [any(c.isdigit() for c in entry[entry.index('EGG') + 3:]) if 'EGG' in entry and entry[entry.index('EGG') + 3].isdigit() else False for entry in new_chan_list]
    seeg_chan = ['_' in x for x in new_chan_list]  # only and all sEEG channels have an '_'
    # Update list_type based on the boolean vectors
    list_type = ['eeg'] * len(new_chan_list)
    for i, (emg, eog, ecg, egg, seeg) in enumerate(zip(emg_chan, eog_chan, ecg_chan, egg_chan, seeg_chan)):
        if emg:
            list_type[i] = 'emg'
        elif eog:
            list_type[i] = 'eog'
        elif ecg:
            list_type[i] = 'ecg'
        elif egg:
            list_type[i] = 'misc'
        elif seeg:
            list_type[i] = 'seeg'
    raw.set_channel_types(dict(zip(new_chan_list, list_type)))
    raw.apply_function(lambda x: x * 1e-6, picks=new_chan_list, channel_wise=False)  # to Volts

    # Creating events for hypnogram
    onset_in_pts = np.hstack((0, data_size / dsamp))
    onset_of_files = np.cumsum(onset_in_pts) / new_sr
    # Annotating end of each file
    duration = np.diff(onset_of_files)
    description = [x[-11:] for x in folderspath]
    annotations = mne.Annotations(onset_of_files[:-1], duration, description)
    if len(hypno_dict_list) > 0:  # creates events of hypnogram
        ep_stages, ep_times = get_hypno_times(hypno_dict_list, onset_of_files[:-1])
        none_ids = np.where(([x is None for x in ep_stages]))
        if len(none_ids) > 0:
            ep_stages[none_ids] = '0'  # labelling 0 to epochs labeled as none

        annotations.append(np.squeeze(ep_times), ep_len, np.squeeze(ep_stages))
    else:
        ep_times = []
        ep_stages = []

    raw = raw.set_annotations(annotations)

    return raw, ep_stages, ep_times


def discover_nights(sub_fold):
    """
    Groups the session folders under `sub_fold` (a subject's Neuralynx "eeg/"
    directory) into "nights": consecutive sessions that carry a valid
    hypnogram, split wherever there is a gap in session indices.

    This consolidates a pattern that used to be copy-pasted (with small
    variations) across several batch scripts in the original repo.

    Parameters
    ----------
    sub_fold : str
        path to the subject's session root, e.g. f"{RAW_DATA_ROOT}/{subject}/eeg/"

    Returns
    -------
    sel_nights_fold : list of np.array
        one array of session-folder names per night
    sel_night_hypnos : list of list
        one list of stage-event dicts (as returned by hypno_from_events) per night
    """
    sub_folders = sorted(listdir(sub_fold))

    events_dicts = [read_event_mrk(sub_fold + x + '/Events.mrk') for x in sub_folders]
    hypno_dict = [hypno_from_events(x) for x in events_dicts]

    valid_hypno_id = np.where([x is not None for x in hypno_dict])[0]

    nhypnos = len(valid_hypno_id)
    not_night = np.hstack((0, 1 + np.where(np.diff(valid_hypno_id) > 1)[0]))
    nnights = len(not_night)
    if not_night[-1] != nhypnos:
        not_night = np.hstack((not_night, nhypnos))
    sel_nights_ids = [valid_hypno_id[not_night[c]:(not_night[c + 1])] for c in range(nnights)]
    sel_nights_fold = [np.array(sub_folders)[x] for x in sel_nights_ids]
    sel_night_hypnos = [[hypno_dict[x][1] for x in y] for y in sel_nights_ids]  # second element is stages info

    return sel_nights_fold, sel_night_hypnos
