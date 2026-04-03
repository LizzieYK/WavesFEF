"""
07_WavesFEF_TMS_search_plot_Fig2ABCD.py

Plot figures for TMS search SVD results

Steps
-----
1. Load log-power data and separate TMS and ShamTMS
2. Permutation tests against baseline for TMS and ShamTMS separately
3. Plot TF maps with significant clusters highlighted
4. Plot topographies for selected time-frequency windows
5. Permutation tests for topographies and plot significant sensors
6. Permutation tests for TMS vs ShamTMS difference
7. Plot TF maps with significant clusters highlighted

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
from mne.stats import permutation_cluster_1samp_test, permutation_cluster_test

from matplotlib.patches import Rectangle
from config import subjects, data_path, preproc_path, conditions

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

# %% load log-power data and separate TMS and ShamTMS, early and late
##################################################################

# initialize lists to hold data across subjects
power_late_TMS_fct_all_suj = []
power_late_shamTMS_fct_all_suj = []

n_freqs = len(EEG_stream.p.freqs)
first_half = first_n_trials * n_freqs

for subject in EEG_stream.p.sub_strings:
    
    # load lpow_Cts
    lpow_Cts = np.load(EEG_stream.p.output_path + subject + '_lpow_Cts.npy')
    # convert fake log-power to power
    power_Cts = (10 ** lpow_Cts) ** 2
    
    # separate TMS and ShamTMS
    power_TMS_fct = power_Cts[:first_half, :, :].mean(2).reshape(n_freqs, first_n_trials, -1)
    power_shamTMS_fct = power_Cts[first_half:, :, :].mean(2).reshape(n_freqs, first_n_trials, -1)
    
    # select only late TMS and late ShamTMS trials based on metadata
    #################################################
    # load behav data: TMS
    metadata_TMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_1_metadata_withBlock.csv'
    metadata_TMS = pd.read_csv(metadata_TMS_fname)
    metadata_TMS = metadata_TMS.iloc[:first_n_trials, :]
    late_TMS_idx = metadata_TMS['TMS_onset_samples'] >= 425
    power_late_TMS_fct = power_TMS_fct[:, late_TMS_idx, :]

    # load behav data: ShamTMS
    metadata_shamTMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_2_metadata_withBlock.csv'
    metadata_shamTMS = pd.read_csv(metadata_shamTMS_fname)
    metadata_shamTMS = metadata_shamTMS.iloc[:first_n_trials, :]
    # if there's nan, replace it with -500
    metadata_shamTMS['TMS_onset_samples'] = metadata_shamTMS['TMS_onset_samples'].fillna(-500)
    late_shamTMS_idx = metadata_shamTMS['TMS_onset_samples'] >= 425
    power_late_shamTMS_fct = power_shamTMS_fct[:, late_shamTMS_idx, :]
    
    # concatenate across subjects
    power_late_TMS_fct_all_suj.append(power_late_TMS_fct.mean(axis=1)) # trial averaging
    power_late_shamTMS_fct_all_suj.append(power_late_shamTMS_fct.mean(axis=1))

# stack across subjects
power_late_TMS_fct_all_suj = np.stack(power_late_TMS_fct_all_suj, axis=1) # (freq, subject, time)
power_late_shamTMS_fct_all_suj = np.stack(power_late_shamTMS_fct_all_suj, axis=1)

# %% Figure 2AC: permutation tests
###################################################

power_cond1_fct = power_late_TMS_fct_all_suj.copy()
power_cond2_fct = power_late_shamTMS_fct_all_suj.copy()

# baseline correction: decibel normalization
baseline = (-1000, -600)
tmin = -1500 #ms because of padding, the minimun frequency is 2Hz in wavelet transform
baseline_start = baseline[0]
baseline_end = baseline[1]
baseline_idx = np.where((np.arange(power_cond1_fct.shape[-1])*EEG_stream.p.tdel + tmin >= baseline_start) & (np.arange(power_cond1_fct.shape[-1])*EEG_stream.p.tdel + tmin <= baseline_end))[0]
baseline_cond1 = power_cond1_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
lpow_TMS_fct = 10 * np.log10(power_cond1_fct / baseline_cond1)
baseline_cond2 = power_cond2_fct[:, :, baseline_idx].mean(axis=2, keepdims=True)
lpow_shamTMS_fct = 10 * np.log10(power_cond2_fct / baseline_cond2)

# slice time of interest
time_range = (-200,1000) # -1000. 1000
time_idx = np.where((np.arange(lpow_TMS_fct.shape[2])*EEG_stream.p.tdel + tmin >= time_range[0]) & (np.arange(lpow_TMS_fct.shape[2])*EEG_stream.p.tdel + tmin <= time_range[1]))[0]
masked_lpow_TMS = lpow_TMS_fct[:, :, time_idx]
masked_lpow_shamTMS = lpow_shamTMS_fct[:, :, time_idx]

# cluster-based permutation test (against baseline)
def run_cluster_test(data_fjt, n_permutations=5000, p_threshold=0.05, t_alpha=0.001):
    """
    Run cluster-based permutation test (1-sample) on TF data.

    Parameters
    ----------
    data : array (freq, subject, time)
    """

    # Transpose to (subject, freq, time)
    data_t = data_fjt.transpose(1, 0, 2)

    # Stats parameters
    tail = 0
    df = data_fjt.shape[1] - 1
    t_thresh = scipy.stats.t.ppf(1 - t_alpha / 2, df=df)

    # Adjacency (freq x time)
    adjacency = mne.stats.combine_adjacency(data_fjt.shape[0], data_fjt.shape[2])

    assert adjacency.shape[0] == data_fjt.shape[0] * data_fjt.shape[2]

    # Run cluster test
    T_obs, clusters, cluster_p_values, _ = permutation_cluster_1samp_test(
        data_t,
        n_permutations=n_permutations,
        threshold=t_thresh,
        tail=tail,
        adjacency=adjacency,
        out_type="mask",
        verbose=True,
    )

    # Keep only significant clusters
    T_obs_plot = np.full_like(T_obs, np.nan)
    for c, p_val in zip(clusters, cluster_p_values):
        if p_val <= p_threshold:
            T_obs_plot[c] = T_obs[c]

    # Build boolean mask
    sig_mask = ~np.isnan(T_obs_plot)

    return T_obs, sig_mask

# Run for TMS
T_obs_TMS, sig_mask_TMS = run_cluster_test(masked_lpow_TMS)

# Run for Sham
T_obs_sham, sig_mask_sham = run_cluster_test(masked_lpow_shamTMS)

n_freqs, _, n_times_full = power_cond1_fct.shape

# TMS
sig_mask_cond1_ft = np.zeros((n_freqs, n_times_full), dtype=bool)
sig_mask_cond1_ft[:, time_idx] = sig_mask_TMS

# Sham
sig_mask_cond2_ft = np.zeros((n_freqs, n_times_full), dtype=bool)
sig_mask_cond2_ft[:, time_idx] = sig_mask_sham


# %% Figure 2AC: TF plots with significance mask overlay
###################################################

colormap = cm.RdBu_r

def compute_top2_peaks(spectrum, t_edges, tlim):
    """Find top 2 peaks in summed TF power."""
    n_times = spectrum.shape[-1]

    if tlim is not None:
        t0 = np.where(t_edges >= tlim[0])[0][0]
        t1 = np.where(t_edges <= tlim[1])[0][-1]
    else:
        t0, t1 = 0, n_times

    power = spectrum[:, t0:t1]
    power_sum = power.sum(axis=0)

    peaks, _ = find_peaks(power_sum)
    peak_values = power_sum[peaks]

    top2 = peaks[np.argsort(peak_values)[-2:]]

    print("peaks idx:", top2 + t0)
    print("peaks time (ms):", t_edges[top2 + t0])

    return power[:, top2[0]], power[:, top2[1]]


def plot_tf_panel(ax, spectrum, sig_mask, title):
    """Single TF panel (TMS or Sham)."""

    # Base TF plot
    p = ax.pcolormesh(
        t_edges,
        np.arange(EEG_stream.p.nFrequencies + 1),
        spectrum,
        cmap=colormap,
        vmin=vmin,
        vmax=vmax,
        alpha=0.5
    )

    # Significance overlay
    if sig_mask is not None:
        spec_sig = np.where(sig_mask, spectrum, np.nan)
        ax.pcolormesh(
            t_edges,
            np.arange(EEG_stream.p.nFrequencies + 1),
            spec_sig,
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            alpha=1
        )

    # Zero line
    ax.axvline(0, color='k', linewidth=1, alpha=0.7)

    # Rectangles
    for x_start, x_end in boxes:
        ax.add_patch(Rectangle(
            (x_start, y0),
            x_end - x_start,
            height,
            fill=False,
            edgecolor='black',
            linewidth=2,
            zorder=10
        ))

    # Axes formatting
    ax.set_title(title)
    ax.set_xlim(tlim)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Frequency (Hz)')

    ax.set_xticks(np.arange(int(t_edges[0]), int(t_edges[-1])+1, 200))
    ax.set_yticks(np.arange(EEG_stream.p.nFrequencies)[::4] + 0.5)
    ax.set_yticklabels(EEG_stream.p.freqs[::4])

    return p


def add_coi(ax):
    """Add cone of influence."""
    left = min(TMS_latency) - t_half
    right = max(TMS_latency) + t_half
    y_idx = np.arange(len(freqs)) + 0.5

    #ax.fill_betweenx(y_idx, left, right, color='k', alpha=0.08, zorder=5)
    ax.plot(left, y_idx, 'k--', alpha=0.6)
    ax.plot(right, y_idx, 'k--', alpha=0.6)

    ax.axvline(min(TMS_latency), color='k', alpha=0.7)
    ax.axvline(max(TMS_latency), color='k', alpha=0.7)


def add_inset(ax, peak1, peak2):
    """Add frequency profile inset."""
    ax_inset = inset_axes(
        ax, width="10%", height="100%", loc='center left',
        bbox_to_anchor=(-0.15, 0, 1, 1),
        bbox_transform=ax.transAxes, borderpad=0
    )

    ax_inset.plot(peak2, y_idx, color='red')
    ax_inset.plot(peak1, y_idx, color='blue')

    ax_inset.set_xlim(power_lim)
    ax_inset.set_ylim(ax.get_ylim())
    ax_inset.invert_xaxis()
    ax_inset.set_xlabel('Power')

    ax_inset.axis('off')


# ---------- Parameters ----------
tlim = (-200, 1000)
TMS_latency = [450, 475]
vlim = (-7.1, 7.1)

# ---------- Data ----------
spectrum_TMS = lpow_TMS_fct.mean(axis=1)
spectrum_sham = lpow_shamTMS_fct.mean(axis=1)

n_times = spectrum_TMS.shape[-1]
t_edges = tmin + np.arange(n_times + 1) * EEG_stream.p.tdel

# ---------- COI ----------
freqs = np.array(EEG_stream.p.freqs)
t_half = EEG_stream.p.N_cycles / (2.0 * freqs) * 1000
y_idx = np.arange(len(freqs)) + 0.5

# ---------- Boxes ----------
freq_indices = np.array([5, 7])
y0, y1 = freq_indices
height = y1 - y0

boxes = [(104, 204), (436, 536)]

# ---------- Peaks ----------
p1_TMS, p2_TMS = compute_top2_peaks(spectrum_TMS, t_edges, tlim)
p1_sham, p2_sham = compute_top2_peaks(spectrum_sham, t_edges, tlim)

power_lim = (
    min(p1_TMS.min(), p2_TMS.min(), p1_sham.min(), p2_sham.min()),
    max(p1_TMS.max(), p2_TMS.max(), p1_sham.max(), p2_sham.max())
)

# ---------- Plot ----------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10))

vmin, vmax = vlim if vlim else (
    min(spectrum_TMS.min(), spectrum_sham.min()),
    max(spectrum_TMS.max(), spectrum_sham.max())
)

p1 = plot_tf_panel(ax1, spectrum_TMS, sig_mask_cond1_ft, 'TMS')
p2 = plot_tf_panel(ax2, spectrum_sham, sig_mask_cond2_ft, 'ShamTMS')

# COI
add_coi(ax1)
add_coi(ax2)

ax1.set_xlim(tlim[0], tlim[1])
ax2.set_xlim(tlim[0], tlim[1])

# Insets
add_inset(ax1, p1_TMS, p2_TMS)
add_inset(ax2, p1_sham, p2_sham)

fig.colorbar(p1, ax=ax1)
fig.colorbar(p2, ax=ax2)

# ---------- Save ----------
fig.savefig('Figures/Fig2AC_TF_TMS_vs_Sham_RdBu_r.png', facecolor='white', dpi=300)
fig.savefig('Figures/Fig2AC_TF_TMS_vs_Sham_RdBu_r.svg', facecolor='white', dpi=300)


# %% Figure2B: topoplots of power at selected time-frequency window
##################################################################

def plot_topo(data, fname, vlim=None, mask=None):
    fig, ax = plt.subplots()

    im, _ = mne.viz.plot_topomap(
        data,
        info_clean,
        cmap='RdBu_r',
        contours=0,
        axes=ax,
        vlim=vlim,
        mask=mask,
        show=False
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('dB change from baseline')

    fig.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close(fig)

# read sensor locations from the first subject's epoch file
reconst_Epoch_Data_f_ref_fname = preproc_path + EEG_stream.p.sub_strings[0] + '_TMS_Condition_1_preproc.fif'
epoch = mne.read_epochs(reconst_Epoch_Data_f_ref_fname, preload=True, verbose=True)
bad_chs = ['TP9', 'TP10', 'Iz']
# get the channels you want to keep
sel = [i for i, ch in enumerate(epoch.info['ch_names']) if ch not in bad_chs]
# create a reduced Info object
info_clean = mne.pick_info(epoch.info, sel=sel)
# find adjacency for the reduced set of channels
adjacency, ch_names = mne.channels.find_ch_adjacency(
    info_clean,
    ch_type='eeg'
)

# select theta
freqs = np.array(EEG_stream.p.freqs)
freq_indices = np.array([5,6])  # select some frequencies for averaging

# select time window 110-210 ms or 475-575 ms
tmin = -1500 # ms
n_times = 751
baseline = (-1000, -600)  # ms
time_vector = np.arange(n_times) * EEG_stream.p.tdel + tmin
boxes = [(104, 204), (436, 536)]
time_indices_dict = {
    (t0, t1): np.where((time_vector >= t0) & (time_vector <= t1))[0]
    for (t0, t1) in boxes
}

# Containers: one list per window
pow_TMS_all = {box: [] for box in boxes}
pow_sham_all = {box: [] for box in boxes}

n_freqs = len(EEG_stream.p.freqs)
n_sensors = EEG_stream.p.nSensors
first_half = first_n_trials * n_freqs

for subject in EEG_stream.p.sub_strings:
    # shape: (400 trials * 17 freqs * 2 conds, 751 times, sensors)
    lpow_Cts = np.load('output/'+subject+'_lpow_Cts.npy')
    # convert fake log-power to power
    power_Cts = (10 ** lpow_Cts) ** 2
    
    # load behav data: TMS
    metadata_TMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_1_metadata_withBlock.csv'
    metadata_TMS = pd.read_csv(metadata_TMS_fname)
    metadata_TMS = metadata_TMS.iloc[:first_n_trials, :]
    late_TMS_idx = metadata_TMS['TMS_onset_samples'] >= 425
    
    # load behav data: ShamTMS
    metadata_shamTMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_2_metadata_withBlock.csv'
    metadata_shamTMS = pd.read_csv(metadata_shamTMS_fname)
    metadata_shamTMS = metadata_shamTMS.iloc[:first_n_trials, :]
    late_shamTMS_idx = metadata_shamTMS['TMS_onset_samples'] >= 425
    
    # DO NOT average over sensors here (freq, trials, times, sensors)
    power_TMS_fcts = power_Cts[:first_half, :, :].reshape(n_freqs, first_n_trials, -1, n_sensors)
    power_shamTMS_fcts = power_Cts[first_half:, :, :].reshape(n_freqs, first_n_trials, -1, n_sensors)
    
    # select late TMS trials only and trial averaging
    power_TMS_fts_late = power_TMS_fcts[:, late_TMS_idx, :, :].mean(axis=1)  # (f, trials, t, sensors)
    power_shamTMS_fts_late = power_shamTMS_fcts[:, late_shamTMS_idx, :, :].mean(axis=1)  # (f, trials, t, sensors)
    
    # baseline normalisation with decibel conversion
    baseline_start = baseline[0]
    baseline_end = baseline[1]
    baseline_idx = np.where((np.arange(power_TMS_fcts.shape[-2])*EEG_stream.p.tdel + tmin >= baseline_start) & (np.arange(power_TMS_fcts.shape[-2])*EEG_stream.p.tdel + tmin <= baseline_end))[0]
    baseline_TMS = power_TMS_fts_late[:, baseline_idx, :].mean(axis=1, keepdims=True)
    baseline_shamTMS = power_shamTMS_fts_late[:, baseline_idx, :].mean(axis=1, keepdims=True)
    # decibel normalization
    lpow_TMS_fts = 10 * np.log10(power_TMS_fts_late / baseline_TMS)
    lpow_shamTMS_fts = 10 * np.log10(power_shamTMS_fts_late / baseline_shamTMS)
    
    # ---------- Loop over time windows (cheap) ----------
    for box in boxes:
        time_indices = time_indices_dict[box]

        sel_TMS = lpow_TMS_fts[freq_indices, :, :][:, time_indices, :]
        sel_sham = lpow_shamTMS_fts[freq_indices, :, :][:, time_indices, :]

        pow_TMS_all[box].append(sel_TMS.mean(axis=(0, 1)))
        pow_sham_all[box].append(sel_sham.mean(axis=(0, 1)))

# make group average for each window
for box in boxes:
    t_start, t_end = box
    suffix = f"{t_start}to{t_end}ms"

    pow_TMS_arr = np.stack(pow_TMS_all[box])
    pow_sham_arr = np.stack(pow_sham_all[box])

    pow_TMS_avg = pow_TMS_arr.mean(axis=0)
    pow_sham_avg = pow_sham_arr.mean(axis=0)

    # ----- stats for FEF-TMS -----
    X = pow_TMS_arr - pow_TMS_arr.mean(axis=1, keepdims=True)

    T_obs, clusters, p_vals, _ = permutation_cluster_1samp_test(
        X,
        adjacency=adjacency,
        n_permutations=5000,
        tail=1,
        threshold=None,
        seed=42
    )

    sig_mask_TMS = np.zeros(T_obs.shape, dtype=bool)
    for c, p in zip(clusters, p_vals):
        if p <= 0.05:
            sig_mask_TMS[c] = True
    
    # ----- stats for ShamTMS -----
    X = pow_sham_arr - pow_sham_arr.mean(axis=1, keepdims=True)
    
    T_obs, clusters, p_vals, _ = permutation_cluster_1samp_test(
        X,
        adjacency=adjacency,
        n_permutations=5000,
        tail=1,
        threshold=None,
        seed=42
    )
    
    sig_mask_sham = np.zeros(T_obs.shape, dtype=bool)
    for c, p in zip(clusters, p_vals):
        if p <= 0.05:
            sig_mask_sham[c] = True

    # ----- plots -----
    vlim = (0, 7.6) if suffix == "436to536ms" else (0, 3.5)        
    plot_topo(pow_TMS_avg, f'Figures/Fig2B_topo_TMS_{suffix}.svg', vlim=vlim, mask=sig_mask_TMS)
    plot_topo(pow_sham_avg, f'Figures/Fig2B_topo_Sham_{suffix}.svg', vlim=vlim, mask=sig_mask_sham)
    
# %% Figure 2D: permutation tests
###################################################

power_TMS_jft = masked_lpow_TMS.transpose(1,0,2)  # subjects x frequencies x timepoints
power_shamTMS_jft = masked_lpow_shamTMS.transpose(1,0,2)

n_conditions = 2
n_observations = power_TMS_jft.shape[0]  # number of subjects
pval = 0.05  # arbitrary
dfn = n_conditions - 1  # degrees of freedom numerator
dfd = n_observations - n_conditions  # degrees of freedom denominator
thresh = scipy.stats.f.ppf(1 - pval, dfn=dfn, dfd=dfd)  # F distribution

F_obs, clusters, cluster_p_values, H0 = permutation_cluster_test(
    [power_TMS_jft, power_shamTMS_jft],
    out_type="mask",
    n_permutations=5000,
    threshold=thresh,
    tail=0,
    seed=np.random.default_rng(seed=42),
)

# %% Figure 2D: TF plots with significance mask overlay
###################################################

tmin = -200
times = np.arange(power_TMS_jft.shape[2]) * EEG_stream.p.tdel + tmin
diff = (power_TMS_jft - power_shamTMS_jft).mean(axis=0)
signs = np.sign(diff)
COI = True

F_obs_plot = np.nan * np.ones_like(F_obs)
for c, p_val in zip(clusters, cluster_p_values):
    if p_val <= 0.05:
        F_obs_plot[c] = F_obs[c] * signs[c]

fig, ax = plt.subplots(1, 1, figsize=(20, 4.5))

t_edges = tmin + np.arange(power_TMS_jft.shape[2] + 1) * EEG_stream.p.tdel  # length = n_times + 1
f_edges = np.arange(EEG_stream.p.nFrequencies+1)

vmax = np.max(np.abs(F_obs))
vmin = -vmax
# plot all TF map in gray
pcm = ax.pcolormesh(t_edges, f_edges, F_obs, cmap='jet', shading='auto', vmin=vmin, vmax=vmax, alpha=0.3)

max_F = np.nanmax(abs(F_obs_plot))
# overlay significant clusters in color
pcm_sig = ax.pcolormesh(t_edges, f_edges, F_obs_plot, cmap='jet', shading='auto', vmin=-vmax, vmax=vmax, alpha=1)

ax.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
ax.axvline(min(TMS_latency), color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)
ax.axvline(max(TMS_latency), color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)

# add cone of influence
left_boundary  = min(TMS_latency) - t_half
right_boundary = max(TMS_latency) + t_half
y_idx = np.arange(len(freqs)) + 0.5
ax.plot(
    left_boundary, y_idx,
    color='k', linestyle='--',
    linewidth=1, alpha=0.6, zorder=6
)
ax.plot(
    right_boundary, y_idx,
    color='k', linestyle='--',
    linewidth=1, alpha=0.6, zorder=6
)

# x axis settings
xtick_labels = np.arange(int(t_edges[0]), int(t_edges[-1])+1, 200)
ax.set_xticks(xtick_labels)
ax.set_xticklabels(xtick_labels)    
ax.set_xlabel('Time (ms)')
# y axis settings
ax.set_ylabel('Frequency (Hz)')
ax.set_yticks(np.arange(EEG_stream.p.nFrequencies)[::4] + 0.5)
ax.set_yticklabels(EEG_stream.p.freqs[::4])
fig.colorbar(pcm, ax=ax)

fig.savefig('Figures/Fig2D_TF_TMS_minus_Sham.png', facecolor='white', transparent=False)
fig.savefig('Figures/Fig2D_TF_TMS_minus_Sham.svg', facecolor='white', transparent=False)

# %%
