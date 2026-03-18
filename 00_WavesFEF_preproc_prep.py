"""
00_WavesFEF_preproc_prep.py

Preprocess EEG (-TMS) data from the WavesFEF experiment.

Main steps:
1. Load raw BrainVision EEG data
2. Visualize trigger events
3. Add channel locations
4. Anonymize data
5. Manually crop experimental block
6. Save block
7. Trim block edges

Author: Yue Kong
"""

# %% Imports
################################################

import os
import numpy as np
import matplotlib.pyplot as plt
import mne
from config import data_path

# %% Load raw EEG data
################################################

suj = "90044T" # example subject, to be changed manually
suj_path = data_path + "raw/" + suj + "/"
vhdr_fname_with_path = suj_path + suj + ".vhdr"

raw = mne.io.read_raw_brainvision(vhdr_fname_with_path, preload=True)
# raw_anony = raw.anonymize()
raw = raw.drop_channels(['31', '32'])

# raw.compute_psd(fmax=80).plot(picks="data",dB=True, exclude="bads")
# raw.plot()

# Sampling rate
sampling_rate = raw.info['sfreq']  # Hz

# %% Visualize trigger events
################################################

events, event_id = mne.events_from_annotations(raw)

event_dict = {
    'DC Correction/': 10001,
    'New Segment/': 99999,
    'Pulse/#1': 1,
    'Pulse/#2': 3,
    'Correct/Resp': 22,
    'Incorrect/Resp': 24,
    'StimOnset': 100,
    'Mask/Onset': 102,
    'Mask/Offset': 104
}

fig = mne.viz.plot_events(
    events, event_id=event_dict, sfreq=raw.info["sfreq"], first_samp=raw.first_samp
)

# example cropping
# short_raw = raw.copy().crop(tmin=0, tmax=60)
# short_raw.plot(n_channels=5, scalings={"eeg": 75e-6}, events=events, event_id=event_dict)

# %%
################################################
# Add channel locations and anonymize data
################################################

# Import Channels positions
EEG_ChanLocs = mne.channels.make_standard_montage(kind='easycap-M1')
EEG_ChanLocs.plot(show_names=True)
# Add Channels positions
raw.set_montage(EEG_ChanLocs, on_missing='warn')
raw.plot_sensors(show_names=True)

# Anonymization
raw_anony = raw.anonymize()

# %%
################################################
# Additional Step: manually cut and save into blocks
################################################

# to be changed manually
first_sample = 21067730 + 5000
second_sample = 22635700 - 2500
tmin = first_sample/sampling_rate
tmax = second_sample/sampling_rate
block_Data_fname = suj_path + suj + '_run22.fif'

# cut data
block = raw_anony.copy().crop(tmin=tmin, tmax=tmax)

# visualize 
events, event_id = mne.events_from_annotations(block)

event_dict = {
    'DC Correction/': 10001,
    'New Segment/': 99999,
    'Pulse/#1': 1,
    'Pulse/#2': 3,
    'Correct/Resp': 22,
    'Incorrect/Resp': 24,
    'StimOnset': 100,
    'Mask/Onset': 102,
    'Mask/Offset': 104
}

fig = mne.viz.plot_events(
    events, event_id=event_dict, sfreq=raw.info["sfreq"], first_samp=block.first_samp
)
# block.plot(n_channels=15, scalings={"eeg": 75e-6}, events=events, event_id=event_dict)

# save block data
block.save(block_Data_fname, overwrite=True)

