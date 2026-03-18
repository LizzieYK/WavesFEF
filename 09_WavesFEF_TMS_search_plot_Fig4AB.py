"""
09_WavesFEF_TMS_search_plot_Fig4AB.py

Plot wave activity in T values for TMS and shamTMS conditions

Steps
-----
1. Load fit data and shift to TMS onset
2. Run cluster-based permutation tests for TMS and shamTMS conditions
3. Plot TF maps of T values with significant clusters highlighted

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
import scipy
import mne
from mne.stats import permutation_cluster_1samp_test

from matplotlib.patches import Rectangle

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

fit_TMS_ave_all_suj = []
fit_shamTMS_ave_all_suj = []

# load everything saved earlier in the output folder
for subject in EEG_stream.p.sub_strings:

    # load fit
    fit_TMS_fct = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_FEF_fit_fct.npy')
    fit_shamTMS_fct = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_ShamTMS_fit_fct.npy')
    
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
        fit_shamTMS_fct = fit_shamTMS_fct[:, ~nan_mask.values, :]
        shamTMS_onset_samples = shamTMS_onset_samples[~nan_mask].to_numpy()
    else:
        shamTMS_onset_samples = shamTMS_onset_samples.to_numpy()

    if subject == 'HACKMA':
        TMS_onset_samples[TMS_onset_samples == 453] = 450
    
    # shift fit to TMS onset
    n_times = fit_TMS_fct.shape[-1]
    times = np.linspace(-1500, 4500, n_times)  # in ms

    fit_TMS_fct_shifted, new_times = shift_fct_to_TMSonset(fit_TMS_fct, times, TMS_onset_samples, downsample)
    fit_shamTMS_fct_shifted, _ = shift_fct_to_TMSonset(fit_shamTMS_fct, times, shamTMS_onset_samples, downsample)
    
    # concatenate across subjects
    fit_TMS_ave_all_suj.append(fit_TMS_fct_shifted.mean(axis=1, keepdims=True))
    fit_shamTMS_ave_all_suj.append(fit_shamTMS_fct_shifted.mean(axis=1, keepdims=True))

# stack across subjects
fit_TMS_ave_all = np.concatenate(fit_TMS_ave_all_suj, axis=1)
fit_shamTMS_ave_all = np.concatenate(fit_shamTMS_ave_all_suj, axis=1)

# %% Figure 4AB: permutation tests
###################################################

fit_cond1_fct = fit_TMS_ave_all.copy()
fit_cond2_fct = fit_shamTMS_ave_all.copy()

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
time_range = (-1000,1000)
time_idx = np.where((np.arange(fit_cond1_fct.shape[2])*EEG_stream.p.tdel + tmin >= time_range[0]) & (np.arange(fit_cond1_fct.shape[2])*EEG_stream.p.tdel + tmin <= time_range[1]))[0]
masked_fit_TMS = fit_cond1_fct_baselined[:, :, time_idx]
masked_fit_shamTMS = fit_cond2_fct_baselined[:, :, time_idx]

def run_cluster_test(data_fjt, time_range, time_idx, EEG_stream, n_permutations=5000, p_thresh=0.05):
    
    # ---- Prepare data ----
    data_transposed = data_fjt.transpose(1, 0, 2)

    # ---- Stats parameters ----
    tail = 0  # two-tailed
    df = data_fjt.shape[1] - 1
    t_thresh = scipy.stats.t.ppf(1 - 0.001 / 2, df=df)

    # ---- Adjacency ----
    adjacency = mne.stats.combine_adjacency(data_fjt.shape[0], data_fjt.shape[2])

    assert adjacency.shape[0] == adjacency.shape[1] == data_fjt.shape[0] * data_fjt.shape[2]

    # ---- Cluster permutation test ----
    T_obs, clusters, cluster_p_values, H0 = permutation_cluster_1samp_test(
        data_transposed,
        n_permutations=n_permutations,
        threshold=t_thresh,
        tail=tail,
        adjacency=adjacency,
        out_type="mask",
        verbose=True,
    )

    # ---- Time vector ----
    tmin = time_range[0]
    times = np.arange(data_fjt.shape[2]) * EEG_stream.p.tdel + tmin

    # ---- Extract significant clusters ----
    T_obs_plot = np.full_like(T_obs, np.nan)

    for c, p_val in zip(clusters, cluster_p_values):
        if p_val <= p_thresh:
            T_obs_plot[c] = T_obs[c]

    # ---- Build mask ----
    full_mask = np.zeros((fit_cond1_fct.shape[0], fit_cond1_fct.shape[2]), dtype=bool)
    full_mask[:, time_idx] = ~np.isnan(T_obs_plot)

    return {
        "T_obs": T_obs,
        "T_obs_plot": T_obs_plot,
        "clusters": clusters,
        "cluster_p_values": cluster_p_values,
        "mask": full_mask,
        "times": times,
    }

results_TMS = run_cluster_test(
    masked_fit_TMS.copy(),
    time_range,
    time_idx,
    EEG_stream
)

results_shamTMS = run_cluster_test(
    masked_fit_shamTMS.copy(),
    time_range,
    time_idx,
    EEG_stream
)

# %% Figure 4AB: TF plots
################################################

for cond, results, data_shape in [
    ('TMS', results_TMS, masked_fit_TMS.shape),
    ('ShamTMS', results_shamTMS, masked_fit_shamTMS.shape),
]:

    T_obs = results["T_obs"]
    T_obs_plot = results["T_obs_plot"]

    fig, ax = plt.subplots(1, 1, figsize=(15, 5))

    # ---- Axes ----
    tmin = time_range[0]
    t_edges = tmin + np.arange(data_shape[2] + 1) * EEG_stream.p.tdel
    f_edges = np.arange(EEG_stream.p.nFrequencies + 1)

    # ---- Color scale ----
    vmax = np.max(T_obs)
    vmin = np.min(T_obs)

    # ---- Background ----
    pcm = ax.pcolormesh(
        t_edges, f_edges, T_obs,
        cmap='jet', shading='auto',
        vmin=vmin, vmax=vmax,
        alpha=0.3
    )

    # ---- Significant clusters ----
    ax.pcolormesh(
        t_edges, f_edges, T_obs_plot,
        cmap='jet', shading='auto',
        vmin=vmin, vmax=vmax,
        alpha=1.0
    )

    # ---- Decorations ----
    ax.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)

    sig_mask = ~np.isnan(T_obs_plot)

    # ---- Axes labels ----
    xticks = np.arange(int(t_edges[0]), int(t_edges[-1]) + 1, 200)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticks)
    ax.set_xlabel('Time (ms)')

    ax.set_ylabel('Frequency (Hz)')
    ax.set_yticks(np.arange(EEG_stream.p.nFrequencies)[::4] + 0.5)
    ax.set_yticklabels(EEG_stream.p.freqs[::4])

    fig.colorbar(pcm, ax=ax, label='T values')

    # ---- Save ----
    title = f'WavesFEF_TxF_waveactivity_in_T_values_{cond}_shifted_to_TMSonset_all_suj'
    fname = 'Figures/' + title.replace(' ', '')

    fig.savefig(fname + '.png', facecolor='white', transparent=False)
    fig.savefig(fname + '.svg', facecolor='white', transparent=False)

    fig.patch.set_facecolor('white')
    display(fig)

    plt.close(fig)


# %%
