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

# %% fix metadata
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
