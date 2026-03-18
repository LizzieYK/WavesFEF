"""
02_WavesFEF_prep_Xcts_metadata.py
Prepare Xcts files and matched log files for the PCA pipeline.

Steps
-----
1. Concatenate preprocessed epochs across runs
2. Export Xcts arrays (trial, time, sensor)
3. Create matched behavioral log file for StimOnset epochs
4. fix metadata

Author: Yue Kong
"""

# %% Imports
################################################
import os
import numpy as np
import pandas as pd
import mne

import config
from config import data_path, preproc_path, badEpoch_EEG_StimOnset, subjects, TMS_cond_v2

# %% Set up paths and parameters
################################################

# to be changed
suj = 'AAB'
TMS_Condition = 'TMS_Condition_2'

suj_path = data_path + 'raw/' + suj + '/'
preproc_path = data_path + 'preproc/' + suj + '/'
runs = config.TMS_cond_v2[suj][TMS_Condition]
current_event_name = 'StimOnset'

# %% concatenate runs and save Xcts file
################################################

all_epochs = []  # List to store all epoch objects

for run in runs:
    reconst_Epoch_Data_f_ref_fname = preproc_path + suj + '_' + run + '_ClTMS_IP_Epoch_' + current_event_name + '_ICA_f_Ref.fif'
    epoch = mne.read_epochs(reconst_Epoch_Data_f_ref_fname, preload=True, verbose=True)
    all_epochs.append(epoch)
    
# Concatenate all epochs into one MNE Epochs object
epochs_combined = mne.concatenate_epochs(all_epochs)

# Extract the data into an array of shape (n_epochs, n_samples, n_sensors)
X = epochs_combined.get_data()
X = X.transpose(0, 2, 1)

# Print the shape to confirm
print(X.shape)

# save the Xcts file for each subject and condition
X_fname = preproc_path + suj + '_' + current_event_name + '_'+ TMS_Condition + '_Xcts.npy'
np.save(X_fname, X)

# save the Xcts file to the TS_etc folder for later usage
if TMS_Condition == 'TMS_Condition_1':
    TMS_Condition_short = 'FEF'
elif TMS_Condition == 'TMS_Condition_2':
    TMS_Condition_short = 'ShamTMS'
X_cts_fname = 'TS_etc/TS_' + suj + '_' + current_event_name + '_'+ TMS_Condition_short + '_avref.npy'
np.save(X_cts_fname, X)

# %% create log file
################################################

# load dataframe with all epochs (before removing bad epochs)
df_merged_fname = suj_path + suj + '_df_merged.csv'
df_merged = pd.read_csv(df_merged_fname)

# add iRun column
iRun = np.repeat(np.arange(1, 23), 72)

# Ensure the length matches
if len(iRun) != len(df_merged):
    raise ValueError("Length mismatch: iRun has {}, but df_merged has {}".format(len(iRun), len(df_merged)))

# Insert the column at the beginning
df_merged.insert(0, 'iRun', iRun)

print(df_merged.head())  # Check the first few rows

# %% remove rows to match with Xcts file
bad_epochs_dict = badEpoch_EEG_StimOnset[suj]

# Collect all indices for bad epochs to drop
rows_to_drop = []

for run_num in range(1, 23):  # Runs 1 to 22
    run_key = f'run{run_num:02d}'  # Format as 'runXX'
    
    if run_key in bad_epochs_dict:  # If the run exists in the dict
        bad_epochs = bad_epochs_dict[run_key]  # Get the list of bad epochs
        if bad_epochs:
            # Get the indices in df_merged that correspond to these bad epochs
            start_idx = (run_num - 1) * 72  # Start index for the run
            bad_indices = [start_idx + ep for ep in bad_epochs]
            rows_to_drop.extend(bad_indices)
# Drop the bad epoch rows
df_merged_cleaned = df_merged.drop(rows_to_drop).reset_index(drop=True)

# Extract valid runs from config and convert to integers
valid_runs = [int(run.replace('run', '')) for run in config.TMS_cond[suj][TMS_Condition]]

# Filter df_merged_cleaned to keep only the rows where iRun is in valid_runs
df_merged_final = df_merged_cleaned[df_merged_cleaned['iRun'].isin(valid_runs)].reset_index(drop=True)

# Print shape to verify
print(f"Original df_merged shape: {df_merged.shape}")
print(f"Cleaned df_merged shape: {df_merged_cleaned.shape}")
print(f"Final df_merged shape after run filtering: {df_merged_final.shape}")

# Save the cleaned DataFrame
df_merged_final_fname = suj_path + suj + '_df_' + current_event_name + '_' + TMS_Condition + '.csv'
df_merged_final.to_csv(df_merged_final_fname, index=False)

# %% additional: fix metadata
#############################################
# set paths
conditions = ['TMS_Condition_1', 'TMS_Condition_2']
current_event_name = 'StimOnset'

for suj in subjects:
    for condition in conditions:
        print('Processing subject ' + suj + ' condition ' + condition)

        suj_path = data_path + "Raw/" + suj + "/"
        
        # concatenate epochs for FEF and vertex respectively
        runs = TMS_cond_v2[suj][condition]
        runs = [r.replace('run', '') for r in runs]

        # load metadata
        meta_fname = data_path + 'metadata/' + suj + '_' + condition + '_metadata.csv'
        metadata = pd.read_csv(meta_fname)

        # Version 1: use drop_log from final epochs, but depends on the number of epochs before rejecting in each run
        block_labels = []
        for run in runs:
            n_trials = 72
            block_labels.extend([int(run)] * n_trials)
         
        epochs_final_fname = preproc_path + suj + '_' + condition + '_preproc.fif'
        epochs_final = mne.read_epochs(epochs_final_fname, preload=True, verbose=True)
        drop_log = epochs_final.drop_log

        keep_mask = [len(reason) == 0 for reason in drop_log]
        block_labels_final = [r for r, keep in zip(block_labels, keep_mask) if keep]

        metadata['block'] = block_labels_final

        metadata.to_csv(meta_fname.replace('.csv', '_withBlock.csv'), index=False)
