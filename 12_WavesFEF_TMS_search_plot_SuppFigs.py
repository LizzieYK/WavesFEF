"""
12_WavesFEF_TMS_search_plot_SuppFigs.py

TF plots of lpow and fit over TMS onset latencies for TMS and shamTMS conditions (Supp Fig 1A-B, Supp Fig 3A-B)

Author: Yue Kong
"""

# %% Imports
################################################

import numpy as np

from make_wavelet import *
from fEM_input_classes import *
from WavesFEF_helpers import *

from config import subjects, data_path, conditions

# %% Set subject and condition strings, parameters, and initialize the EEG stream
################################################

sub_strings = subjects.copy()
cond_strings = conditions.copy()
#grab a subsampling of all the data to have an initial look at the basis vectors
first_n_trials = 400 # try to even the number of trials per subject
downsample = 8 # modify integer upwardsl so we don't exceed memory when doing the initial basis vectors

class parameters:
    pass
parameters.experiment = 'TMS_search'
parameters.tdel = 1000/1000 * downsample #change this to the intersample interval of your experiment
parameters.sub_strings = sub_strings
parameters.cond_strings = cond_strings
parameters.nSensors = 59 #change this to the number of sensors in your data
parameters.N_cycles = 2
parameters.nBases = 3 #initially to see whether 3 or 4 are needed for global waves
parameters.freqs = [ 2.        ,  2.37841423,  2.82842712,  3.36358566,  4.        ,
        4.75682846,  5.65685425,  6.72717132,  8.        ,  9.51365692,
       11.3137085 , 13.45434264, 16.        , 19.02731384, 22.627417  ,
       26.90868529, 32.        ]
parameters.dfreqs = parameters.freqs + [38.05462768]
parameters.nFrequencies = len(parameters.freqs)
parameters.fb = 'EasyCap_xyz_coordinates.csv'
parameters.el = 'EasyCap_edgelist.csv'
parameters.data_path = 'TS_etc/'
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

# %% TF plots of lpow over TMS onset latencies
##################################################################

# initialize lists to hold data across subjects
power_TMS_fct_all_suj = []
power_shamTMS_fct_all_suj = []
fit_TMS_fct_all_suj = []
fit_shamTMS_fct_all_suj = []
TMS_onset_samples_all_suj = []
shamTMS_onset_samples_all_suj = []

n_freqs = len(EEG_stream.p.freqs)
first_half = first_n_trials * n_freqs

# load everything saved earlier in the output folder
for subject in EEG_stream.p.sub_strings:

    # load lpow_Cts
    lpow_Cts = np.load(EEG_stream.p.output_path + subject + '_lpow_Cts.npy')
    # convert fake log-power to power
    power_Cts = (10 ** lpow_Cts) ** 2
    
    # separate TMS and ShamTMS
    power_TMS_fct = power_Cts[:first_half, :, :].mean(2).reshape(n_freqs, first_n_trials, -1)
    power_shamTMS_fct = power_Cts[first_half:, :, :].mean(2).reshape(n_freqs, first_n_trials, -1)
    
    # load behav data: TMS
    metadata_TMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_1_metadata_withBlock.csv'
    metadata_TMS = pd.read_csv(metadata_TMS_fname)
    metadata_TMS = metadata_TMS.iloc[:first_n_trials, :]
    TMS_onset_samples = metadata_TMS['TMS_onset_samples']
    
    metadata_shamTMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_2_metadata_withBlock.csv'
    metadata_shamTMS = pd.read_csv(metadata_shamTMS_fname)
    metadata_shamTMS = metadata_shamTMS.iloc[:first_n_trials, :]
    shamTMS_onset_samples = metadata_shamTMS['TMS_onset_samples']
    # if there's nan, replace it with -500
    shamTMS_onset_samples = shamTMS_onset_samples.fillna(-500)
    
    # load fit
    fit_TMS_fct = np.load(EEG_stream.p.output_path + subject + '_' + 'StimOnset_FEF' + '_fit_fct.npy')
    fit_shamTMS_fct = np.load(EEG_stream.p.output_path + subject + '_' + 'StimOnset_ShamTMS' + '_fit_fct.npy')
    
    # concatenate across subjects
    power_TMS_fct_all_suj.append(power_TMS_fct)
    power_shamTMS_fct_all_suj.append(power_shamTMS_fct)
    fit_TMS_fct_all_suj.append(fit_TMS_fct)
    fit_shamTMS_fct_all_suj.append(fit_shamTMS_fct)
    TMS_onset_samples_all_suj.append(TMS_onset_samples)
    shamTMS_onset_samples_all_suj.append(shamTMS_onset_samples)

# stack across subjects
power_TMS_fct_all_suj = np.concatenate(power_TMS_fct_all_suj, axis=1) # (freq, trial*subject, time)
power_shamTMS_fct_all_suj = np.concatenate(power_shamTMS_fct_all_suj, axis=1)
fit_TMS_fct_all_suj = np.concatenate(fit_TMS_fct_all_suj, axis=1)
fit_shamTMS_fct_all_suj = np.concatenate(fit_shamTMS_fct_all_suj, axis=1)
TMS_onset_samples_all = np.concatenate(TMS_onset_samples_all_suj, axis=0)
shamTMS_onset_samples_all = np.concatenate(shamTMS_onset_samples_all_suj, axis=0)

# %% TF plots of lpow over TMS onset latencies
##################################################################
tmin = -1500 #ms because of padding, the minimun frequency is 2Hz in wavelet transform
tlim = (-500,1000) # -1000. 1000
baseline = (-1000, -600) # -1000, -700
COI = True
vlim = (-2.6, 6.5) #None

# or baseline first, then average across subjects
power_cond1_fct = power_TMS_fct_all_suj.copy()
power_cond2_fct = power_shamTMS_fct_all_suj.copy()
# baseline correction
baseline_start = baseline[0]
baseline_end = baseline[1]
baseline_idx = np.where((np.arange(power_cond1_fct.shape[-1])*EEG_stream.p.tdel + tmin >= baseline_start) & (np.arange(power_cond1_fct.shape[-1])*EEG_stream.p.tdel + tmin <= baseline_end))[0]
baseline_cond1 = power_cond1_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
baseline_cond2 = power_cond2_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
# decibel normalization
lpow_cond1_fct = 10 * np.log10(power_cond1_fct / baseline_cond1)
lpow_cond2_fct = 10 * np.log10(power_cond2_fct / baseline_cond2)
# average across subjects
spectrum_cond1 = lpow_cond1_fct.mean(axis=1) # shape (nFrequencies, nTimes)
spectrum_cond2 = lpow_cond2_fct.mean(axis=1) # shape (nFrequencies, nTimes)

# ATTENTION: not optimal because collapsed participants, and baseline on individual trials...

# too big svgs but all together
timeXfrequency_suj_latencies('WavesFEF_TxF_lpow_TMS_latencies_all_suj', EEG_stream, lpow_cond1_fct, TMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=None, COI=True)
timeXfrequency_suj_latencies('WavesFEF_TxF_lpow_shamTMS_latencies_all_suj', EEG_stream, lpow_cond2_fct, shamTMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=None, COI=True)

# separate small pngs 
save_timeXfrequency_suj_latencies_png('SuppFig1A_WavesFEF_TxF_lpow_TMS_latencies_all_suj',EEG_stream, lpow_cond1_fct, TMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=None, COI=True)
save_timeXfrequency_suj_latencies_png('SuppFig1B_WavesFEF_TxF_lpow_shamTMS_latencies_all_suj',EEG_stream, lpow_cond2_fct, shamTMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=None, COI=True)


# %% TF plots of empirical individual basis vector's wave activity (fit) over TMS onset latencies
##################################################################

tmin = -1500 #ms because of padding, the minimun frequency is 2Hz in wavelet transform
tlim = (-500,1000) # -1000. 1000
baseline = (-1000, -600) # -1000, -700
COI = True
vlim= (-0.075, 0.025) #(0.225,0.285) #vlim = (0.5, 0.65)

# too big svgs but all together
timeXfrequency_suj_latencies('WavesFEF_TxF_waveactivity_TMS_latencies_all_suj', EEG_stream, fit_TMS_fct_all_suj, TMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=baseline, COI=COI)
timeXfrequency_suj_latencies('WavesFEF_TxF_waveactivity_shamTMS_latencies_all_suj', EEG_stream, fit_shamTMS_fct_all_suj, shamTMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=baseline, COI=COI)

# separate small pngs 
save_timeXfrequency_suj_latencies_png('SuppFig3A_WavesFEF_TxF_waveactivity_TMS_latencies_all_suj', EEG_stream, fit_TMS_fct_all_suj, TMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=baseline, COI=COI)
save_timeXfrequency_suj_latencies_png('SuppFig3B_WavesFEF_TxF_waveactivity_shamTMS_latencies_all_suj', EEG_stream, fit_shamTMS_fct_all_suj, shamTMS_onset_samples_all, tmin=tmin, tlim=tlim, vlim=vlim, baseline=baseline, COI=COI)
