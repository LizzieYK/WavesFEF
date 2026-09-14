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
    
    # ---- Half-height (half of max / half of min) crossing lines per frequency ----
    def find_crossing(tvec, row, half_level, start_idx, direction):
        """
        Find the time at which `row` crosses `half_level`, searching from
        start_idx outward. direction=-1 searches backward (before t=0),
        direction=+1 searches forward (after t=0). Returns np.nan if no
        crossing is found. Uses linear interpolation for sub-sample precision.
        """
        n = len(row)
        idx = start_idx
        while 0 <= idx + direction < n:
            y0, y1 = row[idx], row[idx + direction]
            if y0 == half_level:
                return tvec[idx]
            if (y0 - half_level) * (y1 - half_level) < 0:
                t0, t1 = tvec[idx], tvec[idx + direction]
                frac = (half_level - y0) / (y1 - y0)
                return t0 + frac * (t1 - t0)
            idx += direction
        return np.nan

    tvec = t_edges[:-1] + EEG_stream.p.tdel / 2  # bin centers
    zero_idx = int(np.argmin(np.abs(tvec)))

    for f in range(T_obs.shape[0]):
        row = T_obs[f, :]
        row_max = np.nanmax(row)
        row_min = np.nanmin(row)

        # pick the dominant polarity for this frequency
        half_level = row_max / 2 if abs(row_max) >= abs(row_min) else row_min / 2

        t_before = find_crossing(tvec, row, half_level, zero_idx, direction=-1)
        t_after = find_crossing(tvec, row, half_level, zero_idx, direction=+1)

        if not np.isnan(t_before) and not np.isnan(t_after):
            y_pos = f + 0.5  # center of the frequency bin row
            ax.plot(
                [t_before, t_after], [y_pos, y_pos],
                color='black', linewidth=1.5, alpha=0.9,
                marker='|', markersize=8, markeredgewidth=1.5,
                zorder=8, solid_capstyle='butt',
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

# %% Figure 4C: TMS vs ShamTMS direct comparison, permutation test
###################################################
from mne.stats import permutation_cluster_test

fit_TMS_jft = masked_fit_TMS.transpose(1, 0, 2)      # subjects x frequencies x timepoints
fit_shamTMS_jft = masked_fit_shamTMS.transpose(1, 0, 2)

n_conditions = 2
n_observations = fit_TMS_jft.shape[0]  # number of subjects
pval = 0.05  # arbitrary
dfn = n_conditions - 1
dfd = n_observations - n_conditions
thresh = scipy.stats.f.ppf(1 - pval, dfn=dfn, dfd=dfd)

F_obs_diff, clusters_diff, cluster_p_values_diff, H0_diff = permutation_cluster_test(
    [fit_TMS_jft, fit_shamTMS_jft],
    out_type="mask",
    n_permutations=5000,
    threshold=thresh,
    tail=0,
    seed=np.random.default_rng(seed=42),
)

print("TMS vs ShamTMS cluster p-values:", cluster_p_values_diff)

# %% Figure 4C: TF plot with significance mask overlay
###################################################

tmin = time_range[0]
times = np.arange(fit_TMS_jft.shape[2]) * EEG_stream.p.tdel + tmin
diff = (fit_TMS_jft - fit_shamTMS_jft).mean(axis=0)
signs = np.sign(diff)

F_obs_diff_plot = np.nan * np.ones_like(F_obs_diff)
for c, p_val in zip(clusters_diff, cluster_p_values_diff):
    if p_val <= 0.05:
        F_obs_diff_plot[c] = F_obs_diff[c] * signs[c]

fig, ax = plt.subplots(1, 1, figsize=(15, 5))

t_edges = tmin + np.arange(fit_TMS_jft.shape[2] + 1) * EEG_stream.p.tdel
f_edges = np.arange(EEG_stream.p.nFrequencies + 1)

vmax = np.max(np.abs(F_obs_diff))
vmin = -vmax

# background: all F values in gray/transparent
pcm = ax.pcolormesh(t_edges, f_edges, F_obs_diff, cmap='jet', shading='auto',
                     vmin=vmin, vmax=vmax, alpha=0.3)

# overlay significant clusters
pcm_sig = ax.pcolormesh(t_edges, f_edges, F_obs_diff_plot, cmap='jet', shading='auto',
                         vmin=vmin, vmax=vmax, alpha=1.0)

ax.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)

# x axis settings
xticks = np.arange(int(t_edges[0]), int(t_edges[-1]) + 1, 200)
ax.set_xticks(xticks)
ax.set_xticklabels(xticks)
ax.set_xlabel('Time (ms)')

# y axis settings
ax.set_ylabel('Frequency (Hz)')
ax.set_yticks(np.arange(EEG_stream.p.nFrequencies)[::4] + 0.5)
ax.set_yticklabels(EEG_stream.p.freqs[::4])

fig.colorbar(pcm, ax=ax, label='F values')

title = 'WavesFEF_TxF_waveactivity_TMS_vs_ShamTMS_direct_comparison_shifted_to_TMSonset_all_suj'
fname = 'Figures/' + title.replace(' ', '')

fig.savefig(fname + '.png', facecolor='white', transparent=False)
fig.savefig(fname + '.svg', facecolor='white', transparent=False)

fig.patch.set_facecolor('white')
display(fig)
plt.close(fig)

