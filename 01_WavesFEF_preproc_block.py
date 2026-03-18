"""
01_WavesFEF_preproc_block.py
WavesFEF TMS-EEG preprocessing pipeline

Pipeline steps
--------------
1. Load runs
2. Remove TMS pulse artifact
3. Reject and interpolate bad channels
4. Low-pass filtering + downsampling
5. Epoching and rejecting bad epochs
(Optional: repeat steps 6-11 for each subject and condition, or do it after concatenating epochs across runs)
6. ICA removing eye blinks, heartbeats, and muscle artifacts
7. Re-interpolate TMS artifact
8. High-pass filter
9. ICA removing blinks, eye movement, persistent muscle activity, and electrode noise
10. Re-reference: average
11. Final epoch rejection
12. Save fif files and Xcts

Author: Yue Kong
Based on: TESA pipeline (https://github.com/nigelrogasch/TESA/tree/master)
"""

# %% Imports
################################################
import os
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt

from config import (
    data_path,
    raw_path,
    preproc_path,
    metadata_path,
    badC_EEG,
    badEpoch_EEG_StimOnset,
    subjects,
    TMS_cond_v2,
    old_names,
    ch_names
)


# %% Loop through subjects and runs
#############################################

for suj in subjects:
    
    runs = TMS_cond_v2[suj]['TMS_Condition_1'] + TMS_cond_v2[suj]['TMS_Condition_2']
    runs = [r.replace('run', '') for r in runs]

    for run in runs:
        
        # %% Step 1: load block data and cut the edges if necessary
        ################################################

        # load raw data
        suj_path = raw_path + suj + "/"
        block_Data_fname = suj_path + suj + '_run' + run + '.fif'
        raw_anony = mne.io.read_raw(block_Data_fname, preload=True, verbose=True)

        # in case channel names are simply numbers, rename channels
        if '42' in raw_anony.ch_names:
            # Create mapping dictionary
            rename_dict = dict(zip(old_names, ch_names))
            # Apply renaming
            raw_anony.rename_channels(rename_dict)
            
            EEG_ChanLocs = mne.channels.make_standard_montage(kind='easycap-M1')
            # Add Channels positions
            raw_anony.set_montage(EEG_ChanLocs, on_missing='warn')

        # %% Step 2: Cleaning TMS pulse artifact
        ################################################
        
        # Define the time window of the pulse artifact
        tstart = -0.001
        tend = 0.015
        interpWin = [-0.001, 0.001] # in seconds 0.001

        eeg_data = raw_anony.get_data() # ndarray of shape (n_channels, n_times)
        sfreq = raw_anony.info['sfreq']
        n_channels = raw_anony.info['nchan']
        n_times = raw_anony.n_times
        # Convert interpWin to samples
        iW1 = round(interpWin[0]*sfreq)
        iW2 = round(interpWin[1]*sfreq)
        times = raw_anony.times

        # find events
        events, event_dict = mne.events_from_annotations(raw_anony, event_id='auto')
        nevents = len(events)
        event_TMS_pulse1 = event_dict['Stimulus/S  1']
        event_TMS_pulse2 = event_dict['Stimulus/S  3']
        tms_pulse_events = mne.pick_events(events, include=[event_TMS_pulse1, event_TMS_pulse2])

        pre_pulse_samples = int(tstart * sfreq)
        post_pulse_samples = int(tend * sfreq)

        # FIX SAMPLES AND INDEXING
        first_sample = raw_anony.first_samp
        last_sample = raw_anony.last_samp
        tms_pulse_events_TEMP = tms_pulse_events.copy()
        tms_pulse_events_TEMP[:, 0] -= first_sample

        # replace TMS pulse artifact with NaNs
        for event in tms_pulse_events_TEMP:
            event_sample = event[0]
            start_index = max(0, event_sample + pre_pulse_samples)
            end_index = min(eeg_data.shape[1], event_sample + post_pulse_samples)
            eeg_data[:, start_index:end_index] = np.nan

        data_cubic_interpolate = eeg_data.copy()

        # Identify segments with NaNs
        nan_segments = np.isnan(eeg_data[0, :])

        # Find continuous NaN segments and interpolate
        nan_starts = np.where(np.diff(nan_segments.astype(int)) == 1)[0] + 1
        nan_ends = np.where(np.diff(nan_segments.astype(int)) == -1)[0] + 1

        # Interpolate NaNs using a Cubic Spline for each channel
        for start, end in zip(nan_starts, nan_ends):
            if start == 0 or end == n_times:  # Handle NaNs at the edges
                continue
                    
            # Extract time points before and after removed data
            in1 = np.round(start+iW1)  # start index for interpolation
            in2 = np.round(end+iW2)  # end index for interpolation
                    
            x1 = times[in1:in2]
            x = x1-x1[0]
                    
            X = x[np.abs(iW1):-np.abs(iW2)]
            x = np.delete(x, np.s_[np.abs(iW1):-np.abs(iW2)])
                
            for chan in range(n_channels):
                        
                interpData = []
                        
                # Extract data points before and after removed data
                y = eeg_data[chan, in1:in2]
                y = np.delete(y, np.s_[np.abs(iW1):-np.abs(iW2)])
                        
                # Fit cubic function to data points
                p = np.polyfit(x, y, 3)
                        
                # Interpolate missing points
                interpData = np.polyval(p,X)

                # Replace NaNs with interpolated values (only for NaN indices)
                data_cubic_interpolate[chan, start:end] = interpData

        info = raw_anony.info.copy() # Copy the info structure
        cleaned_raw = mne.io.RawArray(data_cubic_interpolate, info) # Create a new Raw object

        # save
        cleaned_raw_fname = suj_path + suj + '_run' + run + '_ClTMS.fif'
        cleaned_raw.save(cleaned_raw_fname, overwrite=True)
        
        # %% Step 3: reject and interpolate bad channels
        ################################################

        cleaned_raw_fname = suj_path + suj + '_run' + run + '_ClTMS.fif'
        cleaned_raw = mne.io.read_raw(cleaned_raw_fname, preload=True, verbose=True)

        # Identify Bad Channels manually and add in config file
        # mne.viz.plot_raw(cleaned_raw, scalings=dict(eeg=50e-6), remove_dc=True, n_channels=16, duration=2)

        bad_channels = badC_EEG[suj][f'run{int(run):02}']
        cleaned_raw.info['bads'] = bad_channels

        # Interpolation
        raw_IP = cleaned_raw.interpolate_bads(mode='accurate')

        # Check Interpolation
        # mne.viz.plot_raw(raw_IP, scalings=dict(eeg=50e-6), remove_dc=True, n_channels=16)

        # Save
        raw_IP_fname = suj_path + suj + '_run' + run + '_ClTMS_IP.fif'
        raw_IP.save(raw_IP_fname, overwrite=True)

        # %% Step 4: Low-pass Filter + Downsampling
        ################################################
        raw_IP_fname = suj_path + suj + '_run' + run + '_ClTMS_IP.fif'
        raw_IP = mne.io.read_raw(raw_IP_fname, preload=True, verbose=True)

        # Filter: method='fir', phase='zero', fir_window='hamming'
        lowpass_freq = 330
        raw_IP_filtered = raw_IP.copy().filter(l_freq=None, h_freq=lowpass_freq)

        # find events
        events, event_id = mne.events_from_annotations(raw_anony, event_id='auto')
        # FIX SAMPLES AND INDEXING
        first_sample = raw_anony.first_samp
        events_TEMP = events.copy()
        events_TEMP[:, 0] -= first_sample

        # downsampling: built-in filter at 1/2 frequency
        raw_IP_ds, events_ds = raw_IP_filtered.copy().resample(sfreq=1000, events=events_TEMP) # downsample to 1000 Hz
        # WARNING:downsampling mess up with the events timing, so feed the events to the resample function

        # %% Step 5: epoching and rejecting bad epochs
        ################################################

        # WARNING: no baseline correction!

        # define events
        event_StimOnset = event_id['Stimulus/S100']
        event_TMS_pulse1 = event_id['Stimulus/S  1']
        #event_TMS_pulse2 = event_id['Stimulus/S  3']
        event_MaskOnset = event_id['Stimulus/S102']
        event_RespCorrect = event_id['Stimulus/S 22']
        event_RespIncorrect = event_id['Stimulus/S 24']

        # select event and time window to epoch around
        current_event = event_StimOnset #event_StimOnset
        current_event_name = 'StimOnset' # 'StimOnset'
        selected_idx = np.where(events_ds[:, 2] == current_event)[0]
        tmin = -2
        tmax = 5 # most generous window
        baseline = None

        # prepare metadata

        # Select relevant events
        StimOnset_idx = np.where(events_ds[:, 2] == event_StimOnset)[0]
        TMS_idx = np.where(events_ds[:, 2] == event_TMS_pulse1)[0]
        Mask_idx = np.where(events_ds[:, 2] == event_MaskOnset)[0]
        event_RespCorrect_idx = np.where(events_ds[:, 2] == event_RespCorrect)[0]
        event_RespIncorrect_idx = np.where(events_ds[:, 2] == event_RespIncorrect)[0]

        # Get event sample indices
        stim_onset_samples = events_ds[StimOnset_idx, 0]  # Sample indices of StimOnset
        tms_samples = events_ds[TMS_idx, 0]  # Sample indices of TMS_pulse1
        mask_samples = events_ds[Mask_idx, 0]  # Sample indices of MaskOnset
        respCorrect_samples = events_ds[event_RespCorrect_idx, 0]  # Sample indices of RespCorrect
        respIncorrect_samples = events_ds[event_RespIncorrect_idx, 0]  # Sample indices of RespIncorrect

        # Compute sample differences for each StimOnset trial
        tms_deltas = []
        mask_deltas = []
        resp_deltas = []  # Store response time in samples
        resp_labels = []  # Store response type: 1 = Correct, 0 = Incorrect, NaN = No response

        for i, stim_sample in enumerate(stim_onset_samples):
            # Find the next StimOnset (if exists) to set a response event cutoff
            next_stim_sample = stim_onset_samples[i + 1] if i + 1 < len(stim_onset_samples) else np.inf

            # Find the closest TMS_pulse1 *after* StimOnset
            tms_after = tms_samples[tms_samples > stim_sample]
            tms_deltas.append(tms_after[0] - stim_sample if len(tms_after) > 0 else np.nan)

            # Find the closest MaskOnset *after* StimOnset
            mask_after = mask_samples[mask_samples > stim_sample]
            mask_deltas.append(mask_after[0] - stim_sample if len(mask_after) > 0 else np.nan)

            # Find the closest RespCorrect *after* StimOnset but before the next StimOnset
            resp_correct_after = respCorrect_samples[(respCorrect_samples > stim_sample) & (respCorrect_samples < next_stim_sample)]
            resp_incorrect_after = respIncorrect_samples[(respIncorrect_samples > stim_sample) & (respIncorrect_samples < next_stim_sample)]

            # Determine which response occurred and store response time
            if len(resp_correct_after) > 0:
                resp_deltas.append(resp_correct_after[0] - stim_sample)
                resp_labels.append(1)  # Correct response
            elif len(resp_incorrect_after) > 0:
                resp_deltas.append(resp_incorrect_after[0] - stim_sample)
                resp_labels.append(0)  # Incorrect response
            else:
                resp_deltas.append(np.nan)
                resp_labels.append(np.nan)  # No response detected

        # Create metadata DataFrame
        metadata = pd.DataFrame({
            'TMS_onset_samples': tms_deltas,
            'Mask_onset_samples': mask_deltas,
            'Resp_onset_samples': resp_deltas,  # Response time relative to StimOnset
            'Resp_correct': resp_labels  # 1 for correct, 0 for incorrect, NaN if no response
        })

        # Epoching with metadata
        Epoch_Data = mne.Epochs(
            raw_IP_ds, events_ds[selected_idx], tmin=tmin, tmax=tmax, 
            baseline=baseline, metadata=metadata, verbose=False)

        # Plot epochs and check for bad epochs
        # Epoch_Data.plot(n_epochs=1, n_channels=16, scalings=dict(eeg=50e-5))
        
        # print rejected epochs
        bads = badEpoch_EEG_StimOnset[suj][f'run{int(run):02}']
        Epoch_Data.drop(bads, reason='Bad epochs', verbose=True)

        Epoch_idx = Epoch_Data.selection
        N = len(events_ds[selected_idx])
        all_epochs = np.arange(N)
        rejected_epochs = np.setdiff1d(all_epochs, Epoch_idx)
        print(f"'run{run}': {rejected_epochs.tolist()}")

        # Save
        Epoch_Data_fname = suj_path + suj + '_run' + run + '_ClTMS_IP_Epoch_' + current_event_name + '.fif'
        Epoch_Data.save(Epoch_Data_fname, overwrite=True)

# %% Step 6: ICA removing eye blinks, heartbeats, and muscle artifacts
################################################
# set backend for plotting, depending on local computer or cluster
# mne.viz.set_browser_backend('matplotlib') # or qt

# change subject 
suj = '90044T' # example subject, change manually
condition = 'TMS_Condition_1' # or 'TMS_Condition_2'

# set subject path
suj_path = data_path + "Raw/" + suj + "/"
current_event_name = 'StimOnset'

# concatenate epochs for FEF-TMS and vertex-TMS respectively
runs = TMS_cond_v2[suj][condition]
runs = [r.replace('run', '') for r in runs]
all_epochs = []
for run in runs:
    Epoch_Data_fname = suj_path + suj + '_run' + run + '_ClTMS_IP_Epoch_' + current_event_name + '.fif'
    Epoch_Data = mne.read_epochs(Epoch_Data_fname, preload=True, verbose=True)
    all_epochs.append(Epoch_Data)
all_epochs = mne.concatenate_epochs(all_epochs)

# high-pass filter before fitting ICA
all_epochs_filt = all_epochs.copy().filter(l_freq=1.0, h_freq=None)
ica = mne.preprocessing.ICA(n_components=15, method="fastica", max_iter="auto", random_state=42).fit(all_epochs_filt)

# get explained variance ratio
explained_var_ratio = ica.get_explained_variance_ratio(all_epochs_filt)
for channel_type, ratio in explained_var_ratio.items():
    print(f"Fraction of {channel_type} variance explained by all components: {ratio}")

ica.plot_sources(all_epochs)

ica.plot_components()

# %%
# manually check component properties
id = [3, 10]
ica.plot_properties(all_epochs, picks=id, psd_args={'fmax': 80})

# %%
# find which ICs to reject and add it in the config file
print(f"ica exclude: {ica.exclude}") # indices chosen based on various plots above

# ica.apply() changes the Raw object in-place, so let's make a copy first:
all_epochs_reconst = all_epochs.copy()
ica.apply(all_epochs_reconst)

# before ICA
# all_epochs.plot(n_epochs=1, n_channels=16, scalings=dict(eeg=50e-5))
# after ICA
# all_epochs_reconst.plot(n_epochs=1, n_channels=16, scalings=dict(eeg=50e-5))

# %% Step 7: re-interpolate around TMS pulses
################################################
# use metadata's TMS onset information

# remove interpolated segments (replace with nans)
tstart = -0.001
tend = 0.015
TMS_interval = 0.025
interpWin = [-0.005, 0.005] # in seconds 0.005 = 5 samples

# Copy epochs to avoid modifying in place (optional but safer)
epochs_masked = all_epochs_reconst.copy()

# Extract sampling frequency
sfreq = epochs_masked.info['sfreq']
times = epochs_masked.times
# Get data array: shape (n_epochs, n_channels, n_times)
data = epochs_masked.get_data()
# get StimOnset index
StimOnset_idx = np.where(np.isclose(all_epochs.times, 0))[0][0]
# interpolation window
iW1 = round(interpWin[0]*sfreq)
iW2 = round(interpWin[1]*sfreq)

# Loop through epochs and mask the artifact window
for i, tms_sample in enumerate(epochs_masked.metadata['TMS_onset_samples']):

    if np.isnan(tms_sample):
        continue
    # TMS onset in epoch coordinates (samples relative to epoch start)
    onset_sample = int(tms_sample)

    # Define artifact window relative to onset
    start_idx_1 = onset_sample + int(tstart * sfreq) + StimOnset_idx
    end_idx_1   = onset_sample + int(tend * sfreq) + StimOnset_idx
    start_idx_2 = start_idx_1 + int(TMS_interval * sfreq) # 25 ms after TMS pulse 1
    end_idx_2   = end_idx_1 + int(TMS_interval * sfreq) # 25 ms after TMS pulse 1

    # Replace with zeros across all channels
    data[i, :, start_idx_1:end_idx_1] = np.nan
    data[i, :, start_idx_2:end_idx_2] = np.nan
    
# Put modified data back into the epochs object
epochs_masked._data = data # shape (n_epochs, n_channels, n_times)

data_cubic_interpolate = data.copy()

for i_epoch in range(data.shape[0]):
    
    # Identify segments with NaNs
    nan_segments = np.isnan(data[i_epoch, 0, :])

    # Find continuous NaN segments and interpolate
    nan_starts = np.where(np.diff(nan_segments.astype(int)) == 1)[0] + 1
    nan_ends = np.where(np.diff(nan_segments.astype(int)) == -1)[0] + 1

    # Interpolate NaNs using a Cubic Spline for each channel
    for start, end in zip(nan_starts, nan_ends):

        # Extract time points before and after removed data
        in1 = np.round(start+iW1)  # start index for interpolation
        in2 = np.round(end+iW2)  # end index for interpolation
        
        x1 = times[in1:in2]
        x = x1-x1[0]
                    
        X = x[np.abs(iW1):-np.abs(iW2)]
        x = np.delete(x, np.s_[np.abs(iW1):-np.abs(iW2)])
                
        for chan in range(data.shape[1]):
                        
            interpData = []
                        
            # Extract data points before and after removed data
            y = data[i_epoch, chan, in1:in2]
            y = np.delete(y, np.s_[np.abs(iW1):-np.abs(iW2)])
                        
            # Fit cubic function to data points
            p = np.polyfit(x, y, 3)
                        
            # Interpolate missing points
            interpData = np.polyval(p,X)

            # Replace NaNs with interpolated values (only for NaN indices)
            data_cubic_interpolate[i_epoch, chan, start:end] = interpData
            
epochs_interp = epochs_masked.copy()
epochs_interp._data = data_cubic_interpolate

# %% Step 8: high-pass filter
################################################

# Filter
l_freq = 0.1
epochs_interp_f = epochs_interp.copy().filter(l_freq=l_freq, h_freq=None, fir_design="firwin", fir_window="hamming", phase="minimum")

# %% Step 9:  ICA removing blinks, eye movement, persistent muscle activity, and electrode noise
################################################

ica = mne.preprocessing.ICA(n_components=15, method="fastica", max_iter="auto", random_state=42).fit(epochs_interp_f)

# get explained variance ratio
explained_var_ratio = ica.get_explained_variance_ratio(epochs_interp_f)
for channel_type, ratio in explained_var_ratio.items():
    print(f"Fraction of {channel_type} variance explained by all components: {ratio}")

ica.plot_sources(epochs_interp_f)

ica.plot_components()

# %%
# manually check component properties
id = [0, 2]
ica.plot_properties(epochs_interp_f, picks=id, psd_args={'fmax': 80})

# EOG ARTEFACT
# Plot EOG artefacts based on frontal channels
# ch_eog = ['Fp2', 'Fp1'] #['F7', 'F8'] #['F7','F8','Fp2']
# for ch in ch_eog:
#     eog_evoked = mne.preprocessing.create_eog_epochs(Epoch_Data, ch_name = ch).average()
#     eog_evoked.apply_baseline(baseline=(None, -0.2))
#     f = eog_evoked.plot_joint()

# blinks
# ica.plot_overlay(segment_filt, exclude=[0], picks="eeg")
# ica.plot_properties(segment_filt, picks=[0, 1])

# %%
# find which ICs to reject and add it in the config file
print(f"ica exclude: {ica.exclude}") # indices chosen based on various plots above

# ica.apply() changes the Raw object in-place, so let's make a copy first:
epochs_interp_f_reconst = epochs_interp_f.copy()
ica.apply(epochs_interp_f_reconst)

# %% Step 10: re-interpolate TMS pulse artifact
#################################################

# remove interpolated segments (replace with nans)
tstart = -0.001
tend = 0.015
TMS_interval = 0.025
interpWin = [-0.005, 0.005] # in seconds 0.005 = 5 samples

# Copy epochs to avoid modifying in place (optional but safer)
epochs_masked = epochs_interp_f_reconst.copy()

# Extract sampling frequency
sfreq = epochs_masked.info['sfreq']
times = epochs_masked.times
# Get data array: shape (n_epochs, n_channels, n_times)
data = epochs_masked.get_data()
# get StimOnset index
StimOnset_idx = np.where(np.isclose(epochs_masked.times, 0))[0][0]
# interpolation window
iW1 = round(interpWin[0]*sfreq)
iW2 = round(interpWin[1]*sfreq)

# Loop through epochs and mask the artifact window
for i, tms_sample in enumerate(epochs_masked.metadata['TMS_onset_samples']):
    if np.isnan(tms_sample):
        continue
    
    # TMS onset in epoch coordinates (samples relative to epoch start)
    onset_sample = int(tms_sample)

    # Define artifact window relative to onset
    start_idx_1 = onset_sample + int(tstart * sfreq) + StimOnset_idx
    end_idx_1   = onset_sample + int(tend * sfreq) + StimOnset_idx
    start_idx_2 = start_idx_1 + int(TMS_interval * sfreq) # 25 ms after TMS pulse 1
    end_idx_2   = end_idx_1 + int(TMS_interval * sfreq) # 25 ms after TMS pulse 1

    # Replace with zeros across all channels
    data[i, :, start_idx_1:end_idx_1] = np.nan
    data[i, :, start_idx_2:end_idx_2] = np.nan
    
# Put modified data back into the epochs object
epochs_masked._data = data # shape (n_epochs, n_channels, n_times)

data_cubic_interpolate = data.copy()

for i_epoch in range(data.shape[0]):
    
    # Identify segments with NaNs
    nan_segments = np.isnan(data[i_epoch, 0, :])

    # Find continuous NaN segments and interpolate
    nan_starts = np.where(np.diff(nan_segments.astype(int)) == 1)[0] + 1
    nan_ends = np.where(np.diff(nan_segments.astype(int)) == -1)[0] + 1

    # Interpolate NaNs using a Cubic Spline for each channel
    for start, end in zip(nan_starts, nan_ends):

        # Extract time points before and after removed data
        in1 = np.round(start+iW1)  # start index for interpolation
        in2 = np.round(end+iW2)  # end index for interpolation
        
        x1 = times[in1:in2]
        x = x1-x1[0]
                    
        X = x[np.abs(iW1):-np.abs(iW2)]
        x = np.delete(x, np.s_[np.abs(iW1):-np.abs(iW2)])
                
        for chan in range(data.shape[1]):
                        
            interpData = []
                        
            # Extract data points before and after removed data
            y = data[i_epoch, chan, in1:in2]
            y = np.delete(y, np.s_[np.abs(iW1):-np.abs(iW2)])
                        
            # Fit cubic function to data points
            p = np.polyfit(x, y, 3)
                        
            # Interpolate missing points
            interpData = np.polyval(p,X)

            # Replace NaNs with interpolated values (only for NaN indices)
            data_cubic_interpolate[i_epoch, chan, start:end] = interpData
            
epochs_interp = epochs_masked.copy()
epochs_interp._data = data_cubic_interpolate

# %% Step 11: Re-reference: average
################################################

# rereference to the average
epochs_interp_ref = epochs_interp.copy().set_eeg_reference('average', projection=False)

# plot PSD to check if the data looks reasonable after all the cleaning steps
# epochs_interp_ref.plot_psd(fmax=80)

# %% Step 12: final epoch rejection
################################################

print(f"'number of epochs before rejection: {run}': {len(epochs_interp_f)}")

epochs_final = epochs_interp_ref.copy()
reject_criteria = dict(eeg=1200e-6)  # 500 µV
epochs_final.drop_bad(reject=reject_criteria)

print(f"'number of epochs after rejection: {run}': {len(epochs_final)}")

#epochs_interp_ref.plot(n_epochs=1, n_channels=32)

# %% Step 13: Save fif files and Xcts
################################################

# Save
epochs_final_fname = preproc_path + suj + '_' + condition + '_preproc.fif'
epochs_final.save(epochs_final_fname, overwrite=True)

# prepare Xcts
epochs_final.drop_channels(['TP9','TP10','Iz'])  # drop outlier channels

# Extract the data into an array of shape (n_epochs, n_samples, n_sensors)
X = epochs_final.get_data()
X = X.transpose(0, 2, 1)

# Print the shape to confirm
print(X.shape)

# save Xcts
X_fname = preproc_path + suj + '_' + current_event_name + '_'+ condition + '_59Ch_Xcts.npy'
np.save(X_fname, X)

# save metadata again
meta_fname = metadata_path + suj + '_' + condition + '_metadata.csv'
meta = epochs_final.metadata
meta.to_csv(meta_fname, index=False)
