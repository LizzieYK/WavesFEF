"""
14_WavesFEF_TMS_search_plot_SuppFigs246.py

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

from config import subjects, data_path, conditions, preproc_path, ch_names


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

# %% Supplementary Figure S4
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

# %% Reusable single-trial / single-participant TF plotting function
################################################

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


def plot_TF_single(
    data_ft,
    time_range,
    EEG_stream,
    title,
    cond='',
    cmap='jet',
    add_half_height_lines=True,
    vmin=None,
    vmax=None,
    save=True,
    save_dir='Figures/',
):
    """
    Plot a time-frequency map for a single trial or single participant
    (no permutation test — just the raw values), with optional half-height
    marker lines per frequency around t=0.

    Parameters
    ----------
    data_ft : np.ndarray, shape (n_freqs, n_times)
        The data to plot (e.g. one trial's or one subject's TF values,
        already baseline-corrected and time-masked as needed).
    time_range : tuple (tmin, tmax)
        Time window in ms corresponding to data_ft's time axis.
    EEG_stream : object
        Needs EEG_stream.p.tdel, EEG_stream.p.nFrequencies, EEG_stream.p.freqs.
    title : str
        Used for the figure title and filename.
    cond : str, optional
        Extra label appended to filename (e.g. 'trial12', 'subj03').
    cmap : str
        Colormap for pcolormesh.
    add_half_height_lines : bool
        Whether to overlay the per-frequency half-height crossing lines.
    vmin, vmax : float, optional
        Color scale limits. Defaults to data min/max.
    save : bool
        Whether to save the figure to disk.
    save_dir : str
        Directory to save into.

    Returns
    -------
    fig, ax
    """

    n_freqs, n_times = data_ft.shape

    fig, ax = plt.subplots(1, 1, figsize=(15, 5))

    # ---- Axes ----
    tmin = time_range[0]
    t_edges = tmin + np.arange(n_times + 1) * EEG_stream.p.tdel
    f_edges = np.arange(EEG_stream.p.nFrequencies + 1)

    # ---- Color scale ----
    if vmax is None:
        vmax = np.nanmax(data_ft)
    if vmin is None:
        vmin = np.nanmin(data_ft)

    # ---- Background ----
    pcm = ax.pcolormesh(
        t_edges, f_edges, data_ft,
        cmap=cmap, shading='auto',
        vmin=vmin, vmax=vmax,
    )

    # ---- Decorations ----
    ax.axvline(0, color='k', linestyle='-', linewidth=1, alpha=0.7, zorder=7)

    # ---- Half-height lines per frequency ----
    if add_half_height_lines:
        tvec = t_edges[:-1] + EEG_stream.p.tdel / 2  # bin centers
        zero_idx = int(np.argmin(np.abs(tvec)))

        for f in range(n_freqs):
            row = data_ft[f, :]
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

    # ---- Axes labels ----
    xticks = np.arange(int(t_edges[0]), int(t_edges[-1]) + 1, 200)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticks)
    ax.set_xlabel('Time (ms)')

    ax.set_ylabel('Frequency (Hz)')
    ax.set_yticks(np.arange(EEG_stream.p.nFrequencies)[::4] + 0.5)
    ax.set_yticklabels(EEG_stream.p.freqs[::4])

    fig.colorbar(pcm, ax=ax, label='Value')

    ax.set_title(f'{title} {cond}'.strip())

    # ---- Save ----
    if save:
        fname_title = f'{title}_{cond}' if cond else title
        fname = save_dir + fname_title.replace(' ', '')
        fig.savefig(fname + '.png', facecolor='white', transparent=False)
        fig.savefig(fname + '.svg', facecolor='white', transparent=False)

    fig.patch.set_facecolor('white')
    display(fig)
    plt.close(fig)

    return fig, ax

# %% plot single-subject and single-trial examples

subj_idx = 6
plot_TF_single(
    masked_fit_TMS[:, subj_idx, :],       # shape (n_freqs, n_times)
    time_range,
    EEG_stream,
    title='WavesFEF_TxF_singlesubj',
    cond=f'TMS_subj{subj_idx}',
)

trial_idx = 16
plot_TF_single(
    fit_TMS_fct_shifted[:,:,time_idx][:, trial_idx, :],
    time_range,
    EEG_stream,
    title='WavesFEF_TxF_singletrial',
    cond=f'trial{trial_idx}',
)

# %% Supplementary Figure S2: individual and grand-average TEPs
#####################################################################

from scipy.signal import butter, filtfilt

def bandpass_filter(data, lowcut, highcut, fs, order=4, axis=1):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=axis)

def baseline_correct(data, times, baseline_window, axis=1):
    """
    Subtract the mean of the baseline window from the data, along `axis` (time).
    data: array with time dimension at `axis`
    times: 1D array of time values matching data.shape[axis]
    baseline_window: (tmin, tmax) in same units as `times`
    """
    tmin, tmax = baseline_window
    baseline_mask = (times >= tmin) & (times <= tmax)
    baseline_mean = data[:, baseline_mask, :].mean(axis=axis, keepdims=True)
    return data - baseline_mean

bad_chs = ['TP9', 'TP10', 'Iz']
# get the channels you want to keep
ch_names = [ch for ch in ch_names if ch not in bad_chs]

rFEF_ch_names = ['F2', 'F4', 'FC2', 'FC4'] # 'AF4']
rFEF_ch_idx = [ch_names.index(ch) for ch in rFEF_ch_names]
Vertex_ch_names = ['Cz', 'C1', 'C2', 'CPz']
Vertex_ch_idx = [ch_names.index(ch) for ch in Vertex_ch_names]

# define a common window (relative to TMS onset) that all subjects can provide
common_tmin, common_tmax = -500, 1000  # ms, adjust as needed
fs = 1000
baseline_window = (-100, -10)  # ms, adjust to avoid overlap with TMS pulse onset

ERP_TMS_rFEF_all_suj = []
ERP_shamTMS_Vertex_all_suj = []
common_times = None

# load everything saved earlier in the output folder
for subject in EEG_stream.p.sub_strings:
    
    # load time series data
    Xcts_TMS_fname = preproc_path + subject + '_StimOnset_TMS_Condition_1_59Ch_Xcts.npy'
    Xcts_TMS = np.load(Xcts_TMS_fname)[:first_n_trials, :, :] # shape: (n_trials, n_times, n_channels)
    
    Xcts_shamTMS_fname = preproc_path + subject + '_StimOnset_TMS_Condition_2_59Ch_Xcts.npy'
    Xcts_shamTMS = np.load(Xcts_shamTMS_fname)[:first_n_trials, :, :]
    
    # --- apply bandpass filter along the time axis (axis=1), before shifting ---
    Xcts_TMS = bandpass_filter(Xcts_TMS, lowcut=3, highcut=45, fs=fs, order=4, axis=1)
    Xcts_shamTMS = bandpass_filter(Xcts_shamTMS, lowcut=3, highcut=45, fs=fs, order=4, axis=1)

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
        Xcts_shamTMS = Xcts_shamTMS[~nan_mask.values, :, :]
        shamTMS_onset_samples = shamTMS_onset_samples[~nan_mask].to_numpy()
    else:
        shamTMS_onset_samples = shamTMS_onset_samples.to_numpy()

    if subject == 'HACKMA':
        TMS_onset_samples[TMS_onset_samples == 453] = 450
    
    # shift fit to TMS onset
    n_times = Xcts_TMS.shape[1]
    times = np.linspace(-2000, 5000, n_times)  # in ms

    Xcts_TMS_shifted, new_times = shift_cts_to_TMSonset(Xcts_TMS, times, TMS_onset_samples, 1)
    Xcts_shamTMS_shifted, new_times_sham = shift_cts_to_TMSonset(Xcts_shamTMS, times, shamTMS_onset_samples, 1)
    
    # --- baseline correction (per-trial), on the shifted, TMS-onset-aligned data ---
    Xcts_TMS_shifted = baseline_correct(Xcts_TMS_shifted, new_times, baseline_window, axis=1)
    Xcts_shamTMS_shifted = baseline_correct(Xcts_shamTMS_shifted, new_times_sham, baseline_window, axis=1)

    # --- crop both to the common window ---
    time_mask_TMS = (new_times >= common_tmin) & (new_times <= common_tmax)
    time_mask_sham = (new_times_sham >= common_tmin) & (new_times_sham <= common_tmax)

    ERP_TMS_rFEF = Xcts_TMS_shifted[:, time_mask_TMS, :][:, :, rFEF_ch_idx].mean(axis=2).mean(axis=0)
    ERP_shamTMS_Vertex = Xcts_shamTMS_shifted[:, time_mask_sham, :][:, :, Vertex_ch_idx].mean(axis=2).mean(axis=0)

    # sanity check: cropped lengths should now match across subjects
    if common_times is None:
        common_times = new_times[time_mask_TMS]

    ERP_TMS_rFEF_all_suj.append(ERP_TMS_rFEF)
    ERP_shamTMS_Vertex_all_suj.append(ERP_shamTMS_Vertex)

# stack across subjects -> (n_subj, new_times)
ERP_TMS_rFEF_all = np.stack(ERP_TMS_rFEF_all_suj)
ERP_shamTMS_Vertex_all = np.stack(ERP_shamTMS_Vertex_all_suj)

# %% Plot grand-average ERP (Herring et al. 2015, Fig 3A style)
################################################

grand_ERP_TMS = ERP_TMS_rFEF_all.mean(axis=0)
grand_ERP_shamTMS = ERP_shamTMS_Vertex_all.mean(axis=0)

# SEM across subjects for shading
sem_TMS = ERP_TMS_rFEF_all.std(axis=0) / np.sqrt(ERP_TMS_rFEF_all.shape[0])
sem_shamTMS = ERP_shamTMS_Vertex_all.std(axis=0) / np.sqrt(ERP_shamTMS_Vertex_all.shape[0])

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(common_times, grand_ERP_TMS, label='rFEF-TMS', color='tab:blue')
ax.fill_between(common_times, grand_ERP_TMS - sem_TMS, grand_ERP_TMS + sem_TMS, alpha=0.3, color='tab:blue')
ax.plot(common_times, grand_ERP_shamTMS, label='Vertex-TMS', color='tab:red')
ax.fill_between(common_times, grand_ERP_shamTMS - sem_shamTMS, grand_ERP_shamTMS + sem_shamTMS, alpha=0.3, color='tab:red')
ax.axvline(0, color='k', linestyle='--', linewidth=1)
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Amplitude (a.u.)')
ax.set_xlim(-200, 800)  # zoom to relevant window, adjust as needed
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('Figures/TMS_triggered_ERP_grand_average.svg', dpi=300)
plt.show()

# %% Single-subject examples (Herring et al. 2015, Fig 4D style)
################################################

n_examples = 3
example_subj_idx = np.random.choice(ERP_TMS_rFEF_all.shape[0], n_examples, replace=False)

fig, axes = plt.subplots(n_examples, 1, figsize=(10, 3 * n_examples), sharex=True)
for i, idx in enumerate(example_subj_idx):
    axes[i].plot(common_times, ERP_TMS_rFEF_all[idx], color='tab:blue')
    axes[i].axvline(0, color='k', linestyle='--', linewidth=1)
    axes[i].set_ylabel('Amplitude (a.u.)')
    axes[i].set_title(f'Subject {EEG_stream.p.sub_strings[idx]}')
    axes[i].set_xlim(-200, 800)
    axes[i].spines['top'].set_visible(False)
    axes[i].spines['right'].set_visible(False)
axes[-1].set_xlabel('Time (ms)')
plt.tight_layout()
plt.savefig('Figures/TMS_triggered_ERP_single_subject_examples.svg', dpi=300)
plt.show()

# %% Supplementary Figure S6: Distribution of single-trial fit values (raw fit and positive signed fit)
################################################

basis_name = 'BasisAP'

# window matching the significant cluster used in Fig 5c
time_range = (-300, 400) #(60, 220)      # ms, post-TMS-onset
freq_range = (2,32) # (4, 7)          # Hz, theta band (adjust to match your actual cluster freq range)

raw_fit_TMS_pooled = []
raw_fit_shamTMS_pooled = []
positive_signed_fit_TMS_pooled = []
positive_signed_fit_shamTMS_pooled = []

for subject in EEG_stream.p.sub_strings:

    # load fit (unsigned, R²-like, bounded [0,1])
    fit_TMS_fct = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_FEF_'+basis_name+'_fit_fct.npy')
    fit_shamTMS_fct = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_ShamTMS_'+basis_name+'_fit_fct.npy')

    # load betas
    beta_TMS_fctb = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_FEF_'+basis_name+'_betas_fctb.npy')
    beta_shamTMS_fctb = np.load(EEG_stream.p.output_path+subject+'_'+'StimOnset_ShamTMS_'+basis_name+'_betas_fctb.npy')

    # make signed wave activity
    bases_id = 0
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
        fit_shamTMS_fct = fit_shamTMS_fct[:, ~nan_mask.values, :]
        signed_fit_shamTMS_fct = signed_fit_shamTMS_fct[:, ~nan_mask.values, :]
        shamTMS_onset_samples = shamTMS_onset_samples[~nan_mask].to_numpy()
    else:
        shamTMS_onset_samples = shamTMS_onset_samples.to_numpy()

    if subject == 'HACKMA':
        TMS_onset_samples[TMS_onset_samples == 453] = 450

    # shift both raw fit and signed fit to TMS onset
    n_times = fit_TMS_fct.shape[-1]
    times = np.linspace(-1500, 4500, n_times)  # in ms

    fit_TMS_fct_shifted, new_times = shift_fct_to_TMSonset(fit_TMS_fct, times, TMS_onset_samples, downsample)
    fit_shamTMS_fct_shifted, _ = shift_fct_to_TMSonset(fit_shamTMS_fct, times, shamTMS_onset_samples, downsample)

    signed_fit_TMS_fct_shifted, _ = shift_fct_to_TMSonset(signed_fit_TMS_fct, times, TMS_onset_samples, downsample)
    signed_fit_shamTMS_fct_shifted, _ = shift_fct_to_TMSonset(signed_fit_shamTMS_fct, times, shamTMS_onset_samples, downsample)

    # --- select time-frequency window matching the significant cluster ---
    freqs = np.asarray(EEG_stream.p.freqs)
    freq_idx = np.where((freqs >= freq_range[0]) & (freqs <= freq_range[1]))[0]
    time_idx = np.where((new_times >= time_range[0]) & (new_times <= time_range[1]))[0]

    # raw fit: unsigned R², bounded [0,1] -> pool all single-trial values in the window
    raw_fit_TMS_window = fit_TMS_fct_shifted[freq_idx, :, :][:, :, time_idx]      # (freq, trial, time)
    raw_fit_shamTMS_window = fit_shamTMS_fct_shifted[freq_idx, :, :][:, :, time_idx]

    raw_fit_TMS_pooled.append(raw_fit_TMS_window.flatten())
    raw_fit_shamTMS_pooled.append(raw_fit_shamTMS_window.flatten())

    # positive signed fit: only AP-dominant (positive) single-trial values
    signed_fit_TMS_window = signed_fit_TMS_fct_shifted[freq_idx, :, :][:, :, time_idx]
    signed_fit_shamTMS_window = signed_fit_shamTMS_fct_shifted[freq_idx, :, :][:, :, time_idx]

    positive_signed_fit_TMS_window = signed_fit_TMS_window[signed_fit_TMS_window > 0]
    positive_signed_fit_shamTMS_window = signed_fit_shamTMS_window[signed_fit_shamTMS_window > 0]

    positive_signed_fit_TMS_pooled.append(positive_signed_fit_TMS_window)
    positive_signed_fit_shamTMS_pooled.append(positive_signed_fit_shamTMS_window)

# pool across all subjects into single 1D arrays
raw_fit_TMS_all = np.concatenate(raw_fit_TMS_pooled)
raw_fit_shamTMS_all = np.concatenate(raw_fit_shamTMS_pooled)
positive_signed_fit_TMS_all = np.concatenate(positive_signed_fit_TMS_pooled)
positive_signed_fit_shamTMS_all = np.concatenate(positive_signed_fit_shamTMS_pooled)

print("n raw fit values (TMS):", len(raw_fit_TMS_all))
print("n positive signed fit values (TMS):", len(positive_signed_fit_TMS_all))

# %% Plot histograms
################################################

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# raw fit distribution (unsigned, bounded [0,1])
axes[0].hist(raw_fit_TMS_all, bins=50, alpha=0.3, label='rFEF-TMS', color='tab:blue', density=True)
axes[0].hist(raw_fit_shamTMS_all, bins=50, alpha=0.3, label='Vertex-TMS', color='tab:red', density=True)
axes[0].set_xlabel('Fit (R²)')
axes[0].set_ylabel('Density')
axes[0].set_title('Distribution of single-trial fit (unsigned)')
axes[0].legend()
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# positive signed fit distribution
axes[1].hist(positive_signed_fit_TMS_all, bins=50, alpha=0.3, label='rFEF-TMS', color='tab:blue', density=True)
axes[1].hist(positive_signed_fit_shamTMS_all, bins=50, alpha=0.3, label='Vertex-TMS', color='tab:red', density=True)
axes[1].set_xlabel('Positive signed fit (AP-dominant)')
axes[1].set_ylabel('Density')
axes[1].set_title('Distribution of single-trial positive signed fit')
axes[1].legend()
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('Figures/single_trial_fit_distributions.svg', dpi=300)
plt.show()

