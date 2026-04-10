"""
10_WavesFEF_TMS_search_plot_Fig5ABC.py

Plot AP wave activity for TMS and shamTMS conditions

Steps
-----
1. Load fit data and shift to TMS onset
2. Plot TF plots for TMS and shamTMS conditions (Fig 5AB)
3. Perform permutation test and plot significant clusters (Fig 5C)

Author: Yue Kong
"""
# %% Imports
################################################

import os
import gc
from time import time
import numpy as np

from make_wavelet import *
from fEM_input_classes import *
from WavesFEF_helpers import *
import scipy
import mne
from mne.stats import permutation_cluster_test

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

# %% load fit data and shift to TMS onset
################################################

basis_name = 'BasisIS'

positive_signed_fit_TMS_fct_ave_all_suj = []
positive_signed_fit_shamTMS_fct_ave_all_suj = []
negative_signed_fit_shamTMS_fct_ave_all_suj = []
negative_signed_fit_TMS_fct_ave_all_suj = []

# load everything saved earlier in the output folder
for subject in EEG_stream.p.sub_strings:

    # load fit
    fit_TMS_fct = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_FEF_'+basis_name+'_fit_fct.npy')
    fit_shamTMS_fct = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_ShamTMS_'+basis_name+'_fit_fct.npy')
    
    # load betas
    beta_TMS_fctb = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_FEF_'+basis_name+'_betas_fctb.npy')
    beta_shamTMS_fctb = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_ShamTMS_'+basis_name+'_betas_fctb.npy')
    
    # make signed wave activity
    bases_id = 0 # there is only one basis in this case, but could be more
    signed_fit_TMS_fct = np.sign(beta_TMS_fctb[:, :, :, bases_id]) * np.abs(fit_TMS_fct)
    signed_fit_shamTMS_fct = np.sign(beta_shamTMS_fctb[:, :, :, bases_id]) * np.abs(fit_shamTMS_fct)
    
    # load behav data: TMS
    metadata_TMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_1_metadata_withBlock.csv'
    metadata_TMS = pd.read_csv(metadata_TMS_fname)
    metadata_TMS = metadata_TMS.iloc[:first_n_trials, :]
    TMS_onset_samples = metadata_TMS['TMS_onset_samples'].to_numpy()
    
    metadata_shamTMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_2_metadata_withBlock.csv'
    metadata_shamTMS = pd.read_csv(metadata_shamTMS_fname)
    metadata_shamTMS = metadata_shamTMS.iloc[:first_n_trials, :]
    shamTMS_onset_samples = metadata_shamTMS['TMS_onset_samples']
    
    # fix nan in 3VDR87
    if subject == '3VDR87':
        nan_mask = shamTMS_onset_samples.isna()
        signed_fit_shamTMS_fct = signed_fit_shamTMS_fct[:, ~nan_mask.values, :]
        shamTMS_onset_samples = shamTMS_onset_samples[~nan_mask].to_numpy()
    else:
        shamTMS_onset_samples = shamTMS_onset_samples.to_numpy()

    if subject == 'HACKMA':
        TMS_onset_samples[TMS_onset_samples == 453] = 450
    
    # shift fit to TMS onset
    n_times = fit_TMS_fct.shape[-1]
    times = np.linspace(-1500, 4500, n_times)  # in ms

    signed_fit_TMS_fct_shifted, new_times = shift_fct_to_TMSonset(signed_fit_TMS_fct, times, TMS_onset_samples, downsample)
    signed_fit_shamTMS_fct_shifted, _ = shift_fct_to_TMSonset(signed_fit_shamTMS_fct, times, shamTMS_onset_samples, downsample)

    # separate positive signed_fit
    positive_signed_fit_TMS_fct = signed_fit_TMS_fct_shifted.copy()
    positive_signed_fit_TMS_fct[signed_fit_TMS_fct_shifted <= 0] = np.nan
    positive_signed_fit_shamTMS_fct = signed_fit_shamTMS_fct_shifted.copy()
    positive_signed_fit_shamTMS_fct[signed_fit_shamTMS_fct_shifted <= 0] = np.nan
    
    # try negative signed_fit as well
    negative_signed_fit_TMS_fct = signed_fit_TMS_fct_shifted.copy()
    negative_signed_fit_TMS_fct[signed_fit_TMS_fct_shifted >= 0] = np.nan
    negative_signed_fit_shamTMS_fct = signed_fit_shamTMS_fct_shifted.copy()
    negative_signed_fit_shamTMS_fct[signed_fit_shamTMS_fct_shifted >= 0] = np.nan

    # concatenate across subjects
    positive_signed_fit_TMS_fct_ave_all_suj.append(np.nanmean(positive_signed_fit_TMS_fct, axis=1, keepdims=True))
    positive_signed_fit_shamTMS_fct_ave_all_suj.append(np.nanmean(positive_signed_fit_shamTMS_fct, axis=1, keepdims=True))
    negative_signed_fit_TMS_fct_ave_all_suj.append(np.nanmean(negative_signed_fit_TMS_fct, axis=1, keepdims=True))
    negative_signed_fit_shamTMS_fct_ave_all_suj.append(np.nanmean(negative_signed_fit_shamTMS_fct, axis=1, keepdims=True))

# stack across subjects
positive_signed_fit_TMS_fct_ave_all = np.concatenate(positive_signed_fit_TMS_fct_ave_all_suj, axis=1)
positive_signed_fit_shamTMS_fct_ave_all = np.concatenate(positive_signed_fit_shamTMS_fct_ave_all_suj, axis=1)
negative_signed_fit_shamTMS_fct_ave_all = np.concatenate(negative_signed_fit_shamTMS_fct_ave_all_suj, axis=1)
negative_signed_fit_TMS_fct_ave_all = np.concatenate(negative_signed_fit_TMS_fct_ave_all_suj, axis=1)

# %% Supplementary Figure 4Aor5: TF plots
###################################################

tmin = new_times[0]
vlim=None #(-0.05,0.05)
baseline=(-1000, -600)
cmap = cm.RdBu_r
tlim = (-300, 400)

timeXfrequency_suj_conds_png('SuppFig_testIS_WavesFEF_TxF_positive_signed_waveactivity_TMS_vs_ShamTMS_shifted_to_TMSonset_all_suj'+basis_name, EEG_stream, positive_signed_fit_TMS_fct_ave_all, positive_signed_fit_shamTMS_fct_ave_all, cond1='TMS', cond2='ShamTMS', tmin=tmin, tlim=tlim, vlim=vlim, baseline=baseline, cmap=cmap)

timeXfrequency_suj_conds_png('SuppFig_testSI_WavesFEF_TxF_negative_signed_waveactivity_TMS_vs_ShamTMS_shifted_to_TMSonset_all_suj'+basis_name, EEG_stream, negative_signed_fit_TMS_fct_ave_all, negative_signed_fit_shamTMS_fct_ave_all, cond1='TMS', cond2='ShamTMS', tmin=tmin, tlim=tlim, vlim=vlim, baseline=baseline, cmap=cmap)

# %% Supplementary Figure 4 or 5: permutation test + TF plots
###################################################

fit_cond1_fct = positive_signed_fit_TMS_fct_ave_all.copy()
fit_cond2_fct = positive_signed_fit_shamTMS_fct_ave_all.copy()

# baseline correction
tmin = new_times[0]
baseline = (-1000, -600)
baseline_start = baseline[0]
baseline_end = baseline[1]
baseline_idx = np.where((np.arange(fit_cond1_fct.shape[-1])*EEG_stream.p.tdel + tmin >= baseline_start) & (np.arange(fit_cond1_fct.shape[-1])*EEG_stream.p.tdel + tmin <= baseline_end))[0]
baseline_cond1 = fit_cond1_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
baseline_cond2 = fit_cond2_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
fit_cond1_fct_baselined = fit_cond1_fct - baseline_cond1
fit_cond2_fct_baselined = fit_cond2_fct - baseline_cond2

# mask time of interest
time_range = (0,250)
tmin = new_times[0]
time_idx = np.where((np.arange(fit_cond1_fct.shape[2])*EEG_stream.p.tdel + tmin >= time_range[0]) & (np.arange(fit_cond1_fct.shape[2])*EEG_stream.p.tdel + tmin <= time_range[1]))[0]
freqs = np.asarray(EEG_stream.p.freqs)
freq_idx = np.where((freqs >= 4) & (freqs <= 7))[0]
masked_fit_TMS = fit_cond1_fct_baselined[freq_idx, :, :][:, :, time_idx]
masked_fit_shamTMS = fit_cond2_fct_baselined[freq_idx, :, :][:, :, time_idx]

WA_TMS_jft = masked_fit_TMS.transpose(1,0,2)  # subjects x frequencies x timepoints
WA_shamTMS_jft = masked_fit_shamTMS.transpose(1,0,2)

n_conditions = 2
n_observations = WA_TMS_jft.shape[0]  # number of subjects
pval = 0.05  # arbitrary
dfn = n_conditions - 1  # degrees of freedom numerator
dfd = n_observations - n_conditions  # degrees of freedom denominator
thresh = scipy.stats.f.ppf(1 - pval, dfn=dfn, dfd=dfd)  # F distribution

#threshold = 6.0
F_obs, clusters, cluster_p_values, H0 = permutation_cluster_test(
    [WA_TMS_jft, WA_shamTMS_jft],
    out_type="mask",
    n_permutations=5000,
    threshold=thresh,
    tail=0,
    seed=np.random.default_rng(seed=42),
)

# plot TF plot with significant clusters highlighted
tmin = time_range[0]
times = np.arange(WA_TMS_jft.shape[2]) * EEG_stream.p.tdel + tmin
diff = (WA_TMS_jft - WA_shamTMS_jft).mean(axis=0)
signs = np.sign(diff)

F_obs_plot = np.nan * np.ones_like(F_obs)
for c, p_val in zip(clusters, cluster_p_values):
    if p_val <= 0.05:
        F_obs_plot[c] = F_obs[c] * signs[c]

fig, ax = plt.subplots(1, 1, figsize=(20, 4.5))

t_edges = tmin + np.arange(WA_TMS_jft.shape[2] + 1) * EEG_stream.p.tdel  # length = n_times + 1
f_edges = np.arange(len(freq_idx)+1)

vmax = np.max(np.abs(F_obs))
vmin = -vmax
# plot all TF map in gray
pcm = ax.pcolormesh(t_edges, f_edges, F_obs, cmap='RdBu_r', shading='auto', vmin=vmin, vmax=vmax, alpha=0.3)

max_F = np.nanmax(abs(F_obs_plot))
# overlay significant clusters in color
pcm_sig = ax.pcolormesh(t_edges, f_edges, F_obs_plot, cmap='RdBu_r', shading='auto', vmin=-vmax, vmax=vmax)
# x axis settings
xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 50)
ax.set_xticks(xtick_labels)
ax.set_xticklabels(xtick_labels)    
ax.set_xlabel('Time (ms)')
# y axis settings
ax.set_ylabel('Frequency (Hz)')
ax.set_yticks(np.arange(len(freq_idx)) + 0.5)
ax.set_yticklabels(freqs[freq_idx])
fig.colorbar(pcm, ax=ax)

# title and saving
title = 'SuppFig_testIS_WavesFEF_TxF_positive_signed_waveactivity_TMS_vs_ShamTMS_shifted_to_TMSonset_all_suj_freqs4to7_time0to250ms'
#fig.suptitle(title)
fig_file = 'Figures/'+title.replace(' ','')+'.png'
fig.savefig(fig_file, facecolor='white', transparent=False)
fig_file = 'Figures/'+title.replace(' ','')+'.svg'
fig.savefig(fig_file, facecolor='white', transparent=False)
rect = fig.patch
rect.set_facecolor('white')
display(fig)
fig.clf()
plt.close(fig)
