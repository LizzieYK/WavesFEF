"""
05_WavesFEF_TMS_search_wavelet.py

Run wavelet and save all relevant outputs

Author: Yue Kong
"""

# %% Imports
################################################

import os
import gc
import numpy as np

from make_wavelet import *
from fEM_input_classes import *
from WavesFEF_helpers import *
from config import subjects, conditions

# %% Set subject and condition strings and parameters
################################################

sub_strings = subjects.copy()
cond_strings = conditions.copy()
#grab a subsampling of all the data to have an initial look at the basis vectors
first_n_trials = 400 # try to even the number of trials per subject
downsample = 8 # modify integer upwardsl so we don't exceed memory when doing the initial basis vectors

# initialize the EEG stream and set parameters
class parameters:
    pass
parameters.experiment = 'TMS_search'
parameters.tdel = 1000/1000 #change this to the intersample interval of your experiment
parameters.sub_strings = sub_strings
parameters.cond_strings = cond_strings
parameters.nSensors = 59 #change this to the number of sensors in your data
parameters.N_cycles = 2 # number of cycles for the wavelet transform; change if necessary
parameters.nBases = 4 #initially to see whether 3 or 4 are needed for global waves
parameters.freqs = [ 2.        ,  2.37841423,  2.82842712,  3.36358566,  4.        ,
        4.75682846,  5.65685425,  6.72717132,  8.        ,  9.51365692,
       11.3137085 , 13.45434264, 16.        , 19.02731384, 22.627417  ,
       26.90868529, 32.        ]
parameters.dfreqs = parameters.freqs + [38.05462768]
parameters.nFrequencies = len(parameters.freqs)
parameters.fb = 'EasyCap_xyz_coordinates.csv'
parameters.el = 'EasyCap_edgelist.csv'
parameters.data_path = 'TS_etc/' #you should make this subfolder as well
parameters.output_path = 'output/' #you should make this subfolder as well
parameters.imaging_path = 'imaging/' #you should make this subfolder as well
parameters.ts_prefix = 'TS_'
parameters.ph_prefix = 'PH_'
parameters.lp_prefix = 'LP_'
parameters.up_prefix = 'UP_'
parameters.ts_suffix = '_avref'
parameters.ph_suffix = '_%dcycles'%parameters.N_cycles
parameters.lp_suffix = '_%dcycles'%parameters.N_cycles
parameters.up_suffix = '_%dcycles'%parameters.N_cycles
parameters.TSSamples = 7001 # change to whatever the number of samples in each trial
parameters.max_of_mins = 0.6 #used for pretty head plots
parameters.units = 1000.0 # mm #conversion cm to metres; change if necessary
EEG_stream = fEM_stream(parameters)

# %% Main loop to run wavelet and save outputs
################################################

phi_jxfcts = {}
uphase_jxfcts = {}
lpow_jxfcts = {}

for subj,subject in enumerate(EEG_stream.p.sub_strings):
    if subject not in phi_jxfcts.keys(): phi_jxfcts[subject] = {}
    if subject not in uphase_jxfcts.keys(): uphase_jxfcts[subject] = {}
    if subject not in lpow_jxfcts.keys(): lpow_jxfcts[subject] = {}
    
    for cond,condition in enumerate(EEG_stream.p.cond_strings):
        if condition not in phi_jxfcts[subject].keys(): phi_jxfcts[subject][condition] = {}
        if condition not in uphase_jxfcts[subject].keys(): uphase_jxfcts[subject][condition] = {}
        if condition not in lpow_jxfcts[subject].keys(): lpow_jxfcts[subject][condition] = {}
        
        # open time-series
        EEG_stream.open_eventTS(subj,'_'+condition)
        
        # wavelet deceomposition
        EEG_wavelet = Wavelet(EEG_stream)
        
        phi_over_f,lpow_over_f = EEG_wavelet.wavelet_over_f(list_of_segments=False)
        
        simple_check_data(phi_over_f,EEG_stream,0,100,6)
        simple_check_data(lpow_over_f,EEG_stream,0,100,6)
        
        # spatial phase unwrapping
        uphase_over_f = EEG_wavelet.spatial_unwrap_over_f(phi_over_f)
        
        simple_check_data(uphase_over_f,EEG_stream,0,100,6)
        
        print(mp('phi_over_f','uphase_over_f','lpow_over_f'))
        
        # store reduced data
        phi_jxfcts[subject][condition] = phi_over_f[:,:first_n_trials,::downsample,:] #fcts
        uphase_jxfcts[subject][condition] = uphase_over_f[:,:first_n_trials,::downsample,:] #fcts
        lpow_jxfcts[subject][condition] = lpow_over_f[:,:first_n_trials,::downsample,:] #fcts
        
        # to save memory
        del phi_over_f, uphase_over_f, lpow_over_f, EEG_wavelet
        gc.collect()

    # %% collapse frequency and condition dimensions
    
    phi_Cts = []
    uphase_Cts = []
    lpow_Cts = []
    
    for cond,condition in enumerate(EEG_stream.p.cond_strings):
        for fr,frequency in enumerate(EEG_stream.p.freqs):
            phi_Cts += [phi_jxfcts[subject][condition][fr]]
            uphase_Cts += [uphase_jxfcts[subject][condition][fr]]
            lpow_Cts += [lpow_jxfcts[subject][condition][fr]]
            
    phi_Cts = np.concatenate(phi_Cts,axis=0)
    uphase_Cts = np.concatenate(uphase_Cts,axis=0)
    lpow_Cts = np.concatenate(lpow_Cts,axis=0)
    
    # save intermediate arrays for each subject
    np.save(EEG_stream.p.output_path+subject+'_phi_Cts.npy',phi_Cts)
    np.save(EEG_stream.p.output_path+subject+'_uphase_Cts.npy',uphase_Cts)
    np.save(EEG_stream.p.output_path+subject+'_lpow_Cts.npy',lpow_Cts)
    
    # %% trial-averaged log-power for each subject
    n_freqs = len(EEG_stream.p.freqs)
    first_half = first_n_trials * n_freqs
    
    # average over sensors
    lpow_TMS_fct = lpow_Cts[:first_half, :, :].mean(2).reshape(n_freqs, first_n_trials, -1)
    lpow_shamTMS_fct = lpow_Cts[first_half:, :, :].mean(2).reshape(n_freqs, first_n_trials, -1)

    np.save(EEG_stream.p.output_path+subject+'_lpow_TMS_fct.npy',lpow_TMS_fct)
    np.save(EEG_stream.p.output_path+subject+'_lpow_shamTMS_fct.npy',lpow_shamTMS_fct)

    print('Finished subject %s'%subject)
    
# %%
