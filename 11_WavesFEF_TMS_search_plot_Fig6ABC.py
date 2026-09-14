"""
11_WavesFEF_TMS_search_plot_Fig6ABC.py

Plot AP wave activity over TMS latency bins (Fig 6A) and
perform FFT + bootstrapping to test for rhythmic modulation across latencies (Fig 6B).
Plot correlation between AP wave activity and dprime across participants and latencies (Fig 6C).

Steps
-----
1. Load fit data and shift to TMS onset
2. Separate trials into TMS latency bins and average AP wave activity within each bin
3. Baseline correct and compute difference between TMS and shamTMS conditions
4. Plot mean AP wave activity across latency bins with dprime overlay (Fig 6A)
5. Perform FFT on the latency-binned AP wave activity and use bootstrapping to assess significance of rhythmic modulation (Fig 6B)
6. Create rose plot of phases at target frequency and perform Rayleigh test for non-uniformity of phases (Fig 6B)
7. Plot correlation between AP wave activity and dprime across participants and latencies (Fig 6C)

Author: Yue Kong
"""

# %% Imports
################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from make_wavelet import *
from fEM_input_classes import *
from WavesFEF_helpers import *

from scipy import stats
from scipy.io import loadmat
from statsmodels.stats.anova import AnovaRM
from scipy.fft import fft, fftfreq

from config import subjects, data_path, conditions, subjects_number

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

basis_name = 'BasisAP'

# separate into 9 TMS latency conditions
n_bins = 9
latency_bins = np.linspace(25, 475, n_bins + 1)

# Containers across subjects
AP_WA_TMS_allbins = [[] for _ in range(n_bins)]
AP_WA_sham_allbins = [[] for _ in range(n_bins)]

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

    # Digitize latencies into bins 0–8
    bin_TMS = np.digitize(TMS_onset_samples, latency_bins) - 1
    bin_sham = np.digitize(shamTMS_onset_samples, latency_bins) - 1

    # Loop over all 9 bins
    for b in range(n_bins):

        mask_TMS = bin_TMS == b
        mask_sham = bin_sham == b

        AP_TMS_bin = positive_signed_fit_TMS_fct[:, mask_TMS, :]
        AP_sham_bin = positive_signed_fit_shamTMS_fct[:, mask_sham, :]

        # Average across trials (axis=1)
        AP_TMS_mean = np.nanmean(AP_TMS_bin, axis=1, keepdims=True)
        AP_sham_mean = np.nanmean(AP_sham_bin, axis=1, keepdims=True)

        # Store per subject
        AP_WA_TMS_allbins[b].append(AP_TMS_mean)
        AP_WA_sham_allbins[b].append(AP_sham_mean)

AP_WA_TMS_allbins = [np.concatenate(x, axis=1) for x in AP_WA_TMS_allbins]
AP_WA_sham_allbins = [np.concatenate(x, axis=1) for x in AP_WA_sham_allbins]

# baseline correction per single participant?
baseline = (-1000, -600)
tmin = new_times[0]
times = np.arange(AP_WA_TMS_allbins[0].shape[-1]) * EEG_stream.p.tdel + tmin
baseline_idx = np.where((times >= baseline[0]) & (times <= baseline[1]))[0]

baselined_TMS = []
baselined_sham = []

for b in range(n_bins):

    data_TMS = AP_WA_TMS_allbins[b]
    data_sham = AP_WA_sham_allbins[b]

    base_TMS = np.nanmean(data_TMS[:, :, baseline_idx], axis=2, keepdims=True)
    base_sham = np.nanmean(data_sham[:, :, baseline_idx], axis=2, keepdims=True)

    baselined_TMS.append(data_TMS - base_TMS)
    baselined_sham.append(data_sham - base_sham)

diff_bins = [baselined_TMS[b] - baselined_sham[b] for b in range(n_bins)]

# now baselined_TMS, baselined_sham, diff_bins contain data for all 9 bins
# each bin: shape (n_freqs, n_subjects, n_times)

# mask TF of interest
time_range = (0, 250)
tmin = new_times[0]
time_idx = np.where((np.arange(baselined_TMS[0].shape[2])*EEG_stream.p.tdel + tmin >= time_range[0]) & (np.arange(baselined_TMS[0].shape[2])*EEG_stream.p.tdel + tmin <= time_range[1]))[0]
freqs = np.asarray(EEG_stream.p.freqs)
freq_idx = np.where((freqs >= 4) & (freqs <= 7))[0]
masked_baselined_TMS = [baselined_TMS[b][freq_idx, :, :][:, :, time_idx].transpose(1,0,2) for b in range(n_bins)]
masked_baselined_sham = [baselined_sham[b][freq_idx, :, :][:, :, time_idx].transpose(1,0,2) for b in range(n_bins)]
masked_WA_diff_bins = [diff_bins[b][freq_idx, :, :][:, :, time_idx].transpose(1,0,2) for b in range(n_bins)]

# mask significant TF points
significant_mask = np.load('significant_mask_positive_signed_fit_TMS_vs_shamTMS_freqs4to7_time0to250ms.npy')
sig_idx = significant_mask.flatten()

WA_TMS_sig = [masked_baselined_TMS[b].reshape(masked_baselined_TMS[b].shape[0], -1)[:, sig_idx] for b in range(n_bins)]
WA_sham_sig = [masked_baselined_sham[b].reshape(masked_baselined_sham[b].shape[0], -1)[:, sig_idx] for b in range(n_bins)]
WA_diff_sig = [masked_WA_diff_bins[b].reshape(masked_WA_diff_bins[b].shape[0], -1)[:, sig_idx] for b in range(n_bins)]

WA_TMS_mean = [np.mean(WA_TMS_sig[b], axis=1) for b in range(n_bins)]
WA_TMS_mean = np.stack(WA_TMS_mean, axis=1)  # shape -> (16, 9)
WA_sham_mean = [np.mean(WA_sham_sig[b], axis=1) for b in range(n_bins)]
WA_sham_mean = np.stack(WA_sham_mean, axis=1)  # shape -> (16, 9)
# calculating the difference between TMS and shamTMS conditions for each participant and latency bin
# using the average of the shamTMS condition across all latency bins as the baseline for each participant
# WA_diff_array = WA_TMS_mean - np.mean(WA_sham_mean, axis=1)[:, None]  # shape -> (16, 9)
# old version
WA_diff_mean = [np.mean(WA_diff_sig[b], axis=1) for b in range(n_bins)]

# %% two way repeated measures ANOVA with factors latency and condition (TMS vs sham)

latencies = [50, 100, 150, 200, 250, 300, 350, 400, 450]  # ms
n_participants = WA_diff_mean[0].shape[0]

# TMS
data_tms = pd.DataFrame(WA_TMS_mean, columns=[f"{lat}ms" for lat in latencies])
data_tms['participant'] = np.arange(1, n_participants + 1)
data_tms['Condition'] = 'TMS'

# Sham
data_sham = pd.DataFrame(WA_sham_mean, columns=[f"{lat}ms" for lat in latencies])
data_sham['participant'] = np.arange(1, n_participants + 1)
data_sham['Condition'] = 'Sham'

data_all = pd.concat([data_tms, data_sham])

df_long = data_all.melt(
    id_vars=['participant', 'Condition'],
    var_name='Latency',
    value_name='WA_diff'
)

anova = AnovaRM(
    df_long,
    depvar='WA_diff',
    subject='participant',
    within=['Condition', 'Latency']
)

res = anova.fit()
print(res)

# %% Figure 6A: WA over TMS latency bins
###################################################

data_to_plot = WA_diff_mean.copy()
latencies = [50, 100, 150, 200, 250, 300, 350, 400, 450]  # ms
n_participants = data_to_plot[0].shape[0]

# Convert to array: shape = (n_latencies, n_participants)
data_array = np.array(data_to_plot)

# Mean across participants for each latency
mean_values = data_array.mean(axis=1)

# 95% Confidence Interval
sem = stats.sem(data_array, axis=1)  # standard error
ci = sem * stats.t.ppf(0.975, df=n_participants-1)

# load average dprime across participants for each latency
data = loadmat("avgTime_dif.mat")
dprime = data['avgTime_dif'][0]  # shape (9,)

# Colors
wa_color = "#1f77b4"      # blue
dp_color = "#8b0000"      # dark red

fig, ax1 = plt.subplots(figsize=(5, 5))

# ---- LEFT AXIS (WA) ----
ax1.plot(latencies, mean_values,
         marker='o', linewidth=2,
         color=wa_color, label="Mean (WA)")

ax1.fill_between(latencies,
                 mean_values - ci,
                 mean_values + ci,
                 color=wa_color, alpha=0.2,
                 label="95% CI")

ax1.set_ylabel("Mean AP wave activity", color=wa_color)
ax1.tick_params(axis='y', colors=wa_color)

# ---- RIGHT AXIS (dprime) ----
ax2 = ax1.twinx()

ax2.plot(latencies, dprime,
         marker='s', linewidth=2,
         color=dp_color, label="dprime")

ax2.set_ylabel("dprime", color=dp_color)
ax2.set_ylim(-0.35, 0.3) #(-0.32,0.27)
ax2.tick_params(axis='y', colors=dp_color)

# ---- Combined legend ----
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

plt.tight_layout()
plt.show()
fig.savefig("Figures/Fig6A_WA_with_dprime_overlay_over_TMS_latencies.svg", dpi=300)
fig.savefig("Figures/Fig6A_WA_with_dprime_overlay_over_TMS_latencies.png", dpi=300)

# %% Figure 6B: FFT + bootstrapping (per-frequency threshold, all frequencies)
###################################################
# Parameters
n_iterations = 100000
dt = 0.05  # 50 ms sampling interval
fs = 1 / dt
target_duration = 4.0
n_target = int(target_duration * fs)

# Convert data to array (n_latencies x n_participants)
data_array = np.array(WA_diff_mean.copy())
n_latencies, n_participants = data_array.shape

# Compute observed FFT
mean_signal = data_array.mean(axis=1)
signal_detrended = mean_signal - np.mean(mean_signal)

fft_obs = np.abs(fft(signal_detrended))
freqs = fftfreq(len(signal_detrended), d=dt)

pos_mask = freqs >= 0
freqs = freqs[pos_mask]
fft_obs = np.abs(fft_obs[pos_mask])

n_freq_bins = len(freqs)

# Initialize null distribution: store the FULL spectrum (all frequencies) per iteration
null_spectrum = np.zeros((n_iterations, n_freq_bins))

for i in range(n_iterations):
    # Shuffle the latencies independently for each participant
    shuffled = np.array([np.random.permutation(data_array[:, p]) for p in range(n_participants)]).T

    # Mean across participants
    mean_shuffled = shuffled.mean(axis=1)

    # Detrend
    mean_shuffled -= np.mean(mean_shuffled)

    # FFT
    fft_shuffled = np.abs(fft(mean_shuffled)[pos_mask])

    # store the full spectrum (all frequencies, no theta mask)
    null_spectrum[i, :] = fft_shuffled

# Compute a threshold FOR EACH FREQUENCY (pointwise, uncorrected)
threshold_per_freq = np.percentile(null_spectrum, 95, axis=0)

# identify which frequencies exceed their own threshold
sig_freqs = freqs[fft_obs > threshold_per_freq]
print("Significant frequencies (uncorrected, pointwise p<0.05):", sig_freqs)

# Plot observed FFT with per-frequency threshold curve
fig, ax = plt.subplots(figsize=(4, 6))
ax.plot(freqs, fft_obs, label="Observed FFT")
ax.plot(freqs, threshold_per_freq, color='black', linestyle='--',
        linewidth=2, label="95% threshold (per frequency)")
ax.set_xlim(-1, 10)
ax.set_ylim(0, 0.08)
ax.set_ylabel("Amplitude", fontdict={'fontname': 'Arial', 'fontweight': 'bold', 'fontsize': 14})
ax.set_xlabel('Frequency (Hz)', fontdict={'fontname': 'Arial', 'fontweight': 'bold', 'fontsize': 14})
ax.tick_params(axis='x', labelsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)
ax.legend()
plt.tight_layout()
plt.show()
fig.savefig('Figures/Fig6B_WA_over_latency_FFT_bootstrap.svg', dpi=300)
fig.savefig('Figures/Fig6B_WA_over_latency_FFT_bootstrap.png', dpi=300)


# %% Figure 6B: rose plot + Rayleigh Test
###################################################

data_to_plot = WA_diff_mean.copy()

latencies = [50, 100, 150, 200, 250, 300, 350, 400, 450]  # ms
n_participants = data_to_plot[0].shape[0]

# Convert to array: shape = (n_latencies, n_participants)
data_array = np.array(data_to_plot)

target_freq = 6.66666667 #6.75

all_phases = []

for sub in np.arange(n_participants):
    
    print(f"Participant {sub+1}")    
    # Your original signal
    signal = data_array[:, sub]  # shape (9,)

    # Sampling parameters
    dt = 0.05          # 50 ms = 0.05 s
    fs = 1 / dt        # 20 Hz
    target_duration = 4.0  # seconds (4000 ms)

    # Target number of samples
    n_target = int(target_duration * fs)  # 80 samples

    # Detrend first (remove DC)
    signal_detrended = signal - np.mean(signal)

    # Zero pad at the end
    padded_signal = np.pad(signal_detrended,
                        (0, n_target - len(signal_detrended)),
                        constant_values=0)
    
    # FFT: no padding
    fft_vals = np.fft.fft(signal_detrended)
    freqs = np.fft.fftfreq(len(signal_detrended), d=dt)

    # Positive frequencies only
    pos_mask = freqs >= 0
    freqs = freqs[pos_mask]
    
    # get phase at target freq
    idx = np.argmin(np.abs(freqs - target_freq))

    phase = np.angle(fft_vals[idx])  # radians
    all_phases.append(phase)

all_phases = np.array(all_phases)

plv = np.abs(np.mean(np.exp(1j * all_phases)))
mean_phase = np.angle(np.mean(np.exp(1j * all_phases)))

print("PLV:", plv)
print("Mean phase (rad):", mean_phase)

# rose plot of phases
fig = plt.figure()
ax = fig.add_subplot(111, polar=True)

# Histogram of individual phases
n_bins = 8
ax.hist(all_phases, bins=n_bins, alpha=0.3, color='gray', edgecolor='black', linewidth=1.2)

# --- Mean phase vector ---
ax.arrow(mean_phase, 0,
         0, plv*2,
         width=0.04,
         head_width=0.15,
         head_length=0.2,
         length_includes_head=True)

# Optional formatting
ax.set_title(f"Phase at target freq {target_freq} Hz (Rose Plot + Mean Vector)")
ax.set_rlim(0, None)

rmax = ax.get_rmax()
ax.set_yticks(np.arange(1, int(np.ceil(rmax)) + 1, 1))
plt.show()

fig.savefig('Figures/Fig6B_WA_over_latency_phase_roseplot.svg', dpi=300)
fig.savefig('Figures/Fig6B_WA_over_latency_phase_roseplot.png', dpi=300)

# Rayleigh test for non-uniformity of phases
from circular_stats import RayleighTest

# Rayleigh Test
rayleigh_test = RayleighTest(all_phases)
rayleigh_test.run_test()
rayleigh_test.print_results()

# %% Figure 6C: Scatter plot of WA vs dprime, one point per participant (averaged across latencies)
################################################
# load individual dprime
data = loadmat("dprime_Dugue_2019.mat")
dprime_TMS = data['dprime_fef']         # shape (21,9)
dprime_shamTMS = data['dprime_vertex']  # shape (21,9)
dprime_shamTMS_ave = np.mean(dprime_shamTMS, axis=1)
dprime_diff = dprime_TMS - dprime_shamTMS_ave[:, None]  # shape (21,9)

# match participants in dprime_diff with those in WA_diff_array
idx = np.array(subjects_number) - 1  # convert to 0-based indexing
dprime_reordered = dprime_diff[idx, :]  # shape (16,9)

# WA
WA = np.array(WA_diff_mean)  # shape (9, 16)
WA = WA.T  # shape (16, 9)

# --- KEY CHANGE: average across latencies (axis=1) to get one value per participant ---
x = np.mean(WA, axis=1)              # shape (16,)
y = np.mean(dprime_reordered, axis=1)  # shape (16,)

# Compute Pearson correlation
pearsons_r, p_value = stats.pearsonr(x, y)

# Linear regression
slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)

# Generate regression line
x_fit = np.linspace(np.min(x), np.max(x), 100)
y_fit = slope * x_fit + intercept

# Compute confidence interval (95%)
n = len(x)
t_val = stats.t.ppf(0.975, df=n-2)
y_pred = slope * x + intercept
residual_std = np.sqrt(np.sum((y - y_pred)**2) / (n - 2))
ci = t_val * residual_std * np.sqrt(
    1/n + (x_fit - np.mean(x))**2 / np.sum((x - np.mean(x))**2)
)

# scatter plot with regression line and confidence band
fig = plt.figure(figsize=(4, 5))
# Scatter
plt.scatter(x, y, alpha=0.7, color='gray', edgecolor='black', s=60)
# Regression line
plt.plot(x_fit, y_fit, linewidth=2, color='black', label=f"Fit: y={slope:.2f}x+{intercept:.2f}")
# Confidence band
plt.fill_between(x_fit, y_fit - ci, y_fit + ci, alpha=0.3, color='gray')

# Labels and title
plt.xlabel("WA (participant mean, across latencies)", fontsize=11)
plt.ylabel("d' (participant mean, across latencies)", fontsize=11)
plt.title(f"r = {pearsons_r:.3f}, p = {p_value:.3e}, n = {n}", fontsize=12)

# Clean up axes for publication
plt.tick_params(axis='both', which='major', labelsize=10)
for spine in ['top', 'right']:
    plt.gca().spines[spine].set_visible(False)
plt.tight_layout()
plt.show()
fig.savefig('Figures/Fig6C_WA_vs_dprime_scatter_subjectlevel.svg', dpi=300)
fig.savefig('Figures/Fig6C_WA_vs_dprime_scatter_subjectlevel.png', dpi=300)

# %% double check the correlation for theta power
################################################

n_bins = 9
latency_bins = np.linspace(25, 475, n_bins + 1)

# Containers across subjects
POW_TMS_allbins = [[] for _ in range(n_bins)]
POW_sham_allbins = [[] for _ in range(n_bins)]

n_freqs = len(EEG_stream.p.freqs)
first_half = first_n_trials * n_freqs

baseline = (-1000, -600)  # baseline window in ms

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
    TMS_onset_samples = metadata_TMS['TMS_onset_samples'].to_numpy()

    metadata_shamTMS_fname = data_path + 'metadata/' + subject + '_TMS_Condition_2_metadata_withBlock.csv'
    metadata_shamTMS = pd.read_csv(metadata_shamTMS_fname)
    metadata_shamTMS = metadata_shamTMS.iloc[:first_n_trials, :]
    shamTMS_onset_samples = metadata_shamTMS['TMS_onset_samples']

    # fix nan in 3VDR87
    if subject == '3VDR87':
        nan_mask = shamTMS_onset_samples.isna()
        power_shamTMS_fct = power_shamTMS_fct[:, ~nan_mask.values, :]
        shamTMS_onset_samples = shamTMS_onset_samples[~nan_mask].to_numpy()
    else:
        shamTMS_onset_samples = shamTMS_onset_samples.to_numpy()

    if subject == 'HACKMA':
        TMS_onset_samples[TMS_onset_samples == 453] = 450

    # shift power to TMS onset
    n_times = power_TMS_fct.shape[-1]
    times = np.linspace(-1500, 4500, n_times)  # in ms

    power_TMS_fct_shifted, new_times = shift_fct_to_TMSonset(power_TMS_fct, times, TMS_onset_samples, downsample)
    power_shamTMS_fct_shifted, _ = shift_fct_to_TMSonset(power_shamTMS_fct, times, shamTMS_onset_samples, downsample)

    # --- dB conversion at trial level (BEFORE averaging across trials) ---
    tmin = new_times[0]
    times_this_subj = np.arange(power_TMS_fct_shifted.shape[-1]) * EEG_stream.p.tdel + tmin
    baseline_idx = np.where((times_this_subj >= baseline[0]) & (times_this_subj <= baseline[1]))[0]

    # baseline: mean power per trial, across baseline window (shape: freq x trial x 1)
    baseline_TMS_trial = np.nanmean(power_TMS_fct_shifted[:, :, baseline_idx], axis=2, keepdims=True)
    baseline_sham_trial = np.nanmean(power_shamTMS_fct_shifted[:, :, baseline_idx], axis=2, keepdims=True)

    # dB normalization per trial
    lpow_TMS_fct_shifted = 10 * np.log10(power_TMS_fct_shifted / baseline_TMS_trial)
    lpow_shamTMS_fct_shifted = 10 * np.log10(power_shamTMS_fct_shifted / baseline_sham_trial)

    # Digitize latencies into bins 0–8
    bin_TMS = np.digitize(TMS_onset_samples, latency_bins) - 1
    bin_sham = np.digitize(shamTMS_onset_samples, latency_bins) - 1

    # Loop over all 9 bins
    for b in range(n_bins):
        mask_TMS = bin_TMS == b
        mask_sham = bin_sham == b

        LPOW_TMS_bin = lpow_TMS_fct_shifted[:, mask_TMS, :]
        LPOW_sham_bin = lpow_shamTMS_fct_shifted[:, mask_sham, :]

        # Average across trials (axis=1), now in dB space
        LPOW_TMS_mean = np.nanmean(LPOW_TMS_bin, axis=1, keepdims=True)
        LPOW_sham_mean = np.nanmean(LPOW_sham_bin, axis=1, keepdims=True)

        # Store per subject
        POW_TMS_allbins[b].append(LPOW_TMS_mean)
        POW_sham_allbins[b].append(LPOW_sham_mean)

POW_TMS_allbins = [np.concatenate(x, axis=1) for x in POW_TMS_allbins]
POW_sham_allbins = [np.concatenate(x, axis=1) for x in POW_sham_allbins]

# POW_TMS_allbins / POW_sham_allbins are now already in dB units (baseline-corrected)
# each bin: shape (n_freqs, n_subjects, n_times)
diff_POW_bins = [POW_TMS_allbins[b] - POW_sham_allbins[b] for b in range(n_bins)]

# now baselined_POW_TMS, baselined_POW_sham, diff_POW_bins are in dB units
# each bin: shape (n_freqs, n_subjects, n_times)

# mask TF of interest
time_range = (0, 250)
tmin = new_times[0]
time_idx = np.where((np.arange(POW_TMS_allbins[0].shape[2])*EEG_stream.p.tdel + tmin >= time_range[0]) & (np.arange(POW_TMS_allbins[0].shape[2])*EEG_stream.p.tdel + tmin <= time_range[1]))[0]
freqs = np.asarray(EEG_stream.p.freqs)
freq_idx = np.where((freqs >= 4) & (freqs <= 7))[0]

masked_POW_TMS = [POW_TMS_allbins[b][freq_idx, :, :][:, :, time_idx].transpose(1,0,2) for b in range(n_bins)]
masked_POW_sham = [POW_sham_allbins[b][freq_idx, :, :][:, :, time_idx].transpose(1,0,2) for b in range(n_bins)]
masked_POW_diff_bins = [diff_POW_bins[b][freq_idx, :, :][:, :, time_idx].transpose(1,0,2) for b in range(n_bins)]

# mask significant TF points (reuse same significance mask, or load a power-specific one if you have it)
significant_mask = np.load('significant_mask_positive_signed_fit_TMS_vs_shamTMS_freqs4to7_time0to250ms.npy')
sig_idx = significant_mask.flatten()

POW_TMS_sig = [masked_POW_TMS[b].reshape(masked_POW_TMS[b].shape[0], -1)[:, sig_idx] for b in range(n_bins)]
POW_sham_sig = [masked_POW_sham[b].reshape(masked_POW_sham[b].shape[0], -1)[:, sig_idx] for b in range(n_bins)]
POW_diff_sig = [masked_POW_diff_bins[b].reshape(masked_POW_diff_bins[b].shape[0], -1)[:, sig_idx] for b in range(n_bins)]

POW_TMS_mean = [np.mean(POW_TMS_sig[b], axis=1) for b in range(n_bins)]
POW_TMS_mean = np.stack(POW_TMS_mean, axis=1)  # shape -> (16, 9)
POW_sham_mean = [np.mean(POW_sham_sig[b], axis=1) for b in range(n_bins)]
POW_sham_mean = np.stack(POW_sham_mean, axis=1)  # shape -> (16, 9)

POW_diff_mean = [np.mean(POW_diff_sig[b], axis=1) for b in range(n_bins)]

# %% Figure 6C (power version): Scatter plot of Power vs dprime, one point per participant (averaged across latencies)
################################################
# load individual dprime
data = loadmat("dprime_Dugue_2019.mat")
dprime_TMS = data['dprime_fef']         # shape (21,9)
dprime_shamTMS = data['dprime_vertex']  # shape (21,9)
dprime_shamTMS_ave = np.mean(dprime_shamTMS, axis=1)
dprime_diff = dprime_TMS - dprime_shamTMS_ave[:, None]  # shape (21,9)

# match participants in dprime_diff with those in POW_diff_array
idx = np.array(subjects_number) - 1  # convert to 0-based indexing
dprime_reordered = dprime_diff[idx, :]  # shape (16,9)

# Power (replacing WA)
POW = np.array(POW_diff_mean)  # shape (9, 16)
POW = POW.T  # shape (16, 9)

# --- average across latencies (axis=1) to get one value per participant ---
x = np.mean(POW, axis=1)               # shape (16,)
y = np.mean(dprime_reordered, axis=1)  # shape (16,)

# Compute Pearson correlation
pearsons_r, p_value = stats.pearsonr(x, y)

# Linear regression
slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)

# Generate regression line
x_fit = np.linspace(np.min(x), np.max(x), 100)
y_fit = slope * x_fit + intercept

# Compute confidence interval (95%)
n = len(x)
t_val = stats.t.ppf(0.975, df=n-2)
y_pred = slope * x + intercept
residual_std = np.sqrt(np.sum((y - y_pred)**2) / (n - 2))
ci = t_val * residual_std * np.sqrt(
    1/n + (x_fit - np.mean(x))**2 / np.sum((x - np.mean(x))**2)
)

# scatter plot with regression line and confidence band
fig = plt.figure(figsize=(4, 5))
# Scatter
plt.scatter(x, y, alpha=0.7, color='gray', edgecolor='black', s=60)
# Regression line
plt.plot(x_fit, y_fit, linewidth=2, color='black', label=f"Fit: y={slope:.2f}x+{intercept:.2f}")
# Confidence band
plt.fill_between(x_fit, y_fit - ci, y_fit + ci, alpha=0.3, color='gray')

# Labels and title
plt.xlabel("Power (dB, participant mean across latencies)", fontsize=11)
plt.ylabel("d' (participant mean across latencies)", fontsize=11)
plt.title(f"r = {pearsons_r:.3f}, p = {p_value:.3e}, n = {n}", fontsize=12)

# Clean up axes for publication
plt.tick_params(axis='both', which='major', labelsize=10)
for spine in ['top', 'right']:
    plt.gca().spines[spine].set_visible(False)
plt.tight_layout()
plt.show()
fig.savefig('Figures/Fig6C_Power_vs_dprime_scatter_subjectlevel.svg', dpi=300)
fig.savefig('Figures/Fig6C_Power_vs_dprime_scatter_subjectlevel.png', dpi=300)


# %% Save power_wide.csv (same shape/structure as WA_wide.csv)
################################################

latencies = [50, 100, 150, 200, 250, 300, 350, 400, 450]
lat_cols = [f"lat_{lat}" for lat in latencies]

# POW shape is (16, 9): subjects x latencies, matching WA_diff_mean's shape
df_POW = pd.DataFrame(POW, columns=lat_cols)
df_POW.insert(0, 'subject', np.arange(POW.shape[0]))  # 0-based index, matching WA_wide.csv

df_POW.to_csv('power_wide.csv', index=False)
print(df_POW.head())

# %%
