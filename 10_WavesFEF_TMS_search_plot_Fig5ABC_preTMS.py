"""
14_WavesFEF_TMS_search_plot_Fig5ABD_preTMS.py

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

basis_name = 'BasisAP'

positive_signed_fit_TMS_fct_ave_all_suj = []
positive_signed_fit_shamTMS_fct_ave_all_suj = []
negative_signed_fit_TMS_fct_ave_all_suj = []
negative_signed_fit_shamTMS_fct_ave_all_suj = []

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
    
    # separate negative signed_fit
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
negative_signed_fit_TMS_fct_ave_all = np.concatenate(negative_signed_fit_TMS_fct_ave_all_suj, axis=1)
negative_signed_fit_shamTMS_fct_ave_all = np.concatenate(negative_signed_fit_shamTMS_fct_ave_all_suj, axis=1)

# %% Time series of theta-band signed wave activity (no baseline correction)
################################################

freqs = np.asarray(EEG_stream.p.freqs)
freq_mask = np.where((freqs >= 4) & (freqs <= 7))[0]

# average across theta frequencies, keep subject dimension
AP_theta_TMS_st = positive_signed_fit_TMS_fct_ave_all[freq_mask, :, :].mean(axis=0)      # (subj, time)
AP_theta_sham_st = positive_signed_fit_shamTMS_fct_ave_all[freq_mask, :, :].mean(axis=0)  # (subj, time)
PA_theta_TMS_st = negative_signed_fit_TMS_fct_ave_all[freq_mask, :, :].mean(axis=0)      # (subj, time)
PA_theta_sham_st = negative_signed_fit_shamTMS_fct_ave_all[freq_mask, :, :].mean(axis=0)  # (subj, time)

# grand-average across subjects, plus SEM for shading
grand_AP_theta_TMS = AP_theta_TMS_st.mean(axis=0)
grand_AP_theta_sham = AP_theta_sham_st.mean(axis=0)
grand_PA_theta_TMS = PA_theta_TMS_st.mean(axis=0)
grand_PA_theta_sham = PA_theta_sham_st.mean(axis=0)

sem_AP_theta_TMS = AP_theta_TMS_st.std(axis=0) / np.sqrt(AP_theta_TMS_st.shape[0])
sem_AP_theta_sham = AP_theta_sham_st.std(axis=0) / np.sqrt(AP_theta_sham_st.shape[0])
sem_PA_theta_TMS = PA_theta_TMS_st.std(axis=0) / np.sqrt(PA_theta_TMS_st.shape[0])
sem_PA_theta_sham = PA_theta_sham_st.std(axis=0) / np.sqrt(PA_theta_sham_st.shape[0])

# %% Plot
################################################

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(new_times, grand_AP_theta_TMS, label='rFEF-TMS (AP)', color='tab:blue')
ax.fill_between(new_times, grand_AP_theta_TMS - sem_AP_theta_TMS, grand_AP_theta_TMS + sem_AP_theta_TMS, alpha=0.3, color='tab:blue')
ax.plot(new_times, grand_AP_theta_sham, label='Vertex-TMS (AP)', color='tab:red')
ax.fill_between(new_times, grand_AP_theta_sham - sem_AP_theta_sham, grand_AP_theta_sham + sem_AP_theta_sham, alpha=0.3, color='tab:red')
ax.plot(new_times, -grand_PA_theta_TMS, label='rFEF-TMS (PA)', color='tab:cyan')
ax.fill_between(new_times, -(grand_PA_theta_TMS - sem_PA_theta_TMS), -(grand_PA_theta_TMS + sem_PA_theta_TMS), alpha=0.3, color='tab:cyan')
ax.plot(new_times, -grand_PA_theta_sham, label='Vertex-TMS (PA)', color='tab:orange')
ax.fill_between(new_times, -(grand_PA_theta_sham - sem_PA_theta_sham), -(grand_PA_theta_sham + sem_PA_theta_sham), alpha=0.3, color='tab:orange')
ax.axvline(0, color='k', linestyle='--', linewidth=1)
ax.set_xlabel('Time (ms)')
ax.set_ylabel('AP or PA wave activity, theta band')
ax.set_xlim(-1000, 1000)
ax.set_ylim(0.1, 0.2)
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.title('Theta-band AP/PA wave activity around TMS onset')
plt.savefig('Figures/theta_AP_PA_waveactivity_timeseries_no_baseline.svg', dpi=300)
plt.show()

# %%

import pandas as pd
import numpy as np
from statsmodels.stats.anova import AnovaRM

#window = (-1000, -250)  # ms, adjust to match your actual reported window
window = (60, 220)
window_idx = np.where((new_times >= window[0]) & (new_times <= window[1]))[0]

AP_theta_TMS_win = AP_theta_TMS_st[:, window_idx].mean(axis=1)
PA_theta_TMS_win = PA_theta_TMS_st[:, window_idx].mean(axis=1)
AP_theta_sham_win = AP_theta_sham_st[:, window_idx].mean(axis=1)
PA_theta_sham_win = PA_theta_sham_st[:, window_idx].mean(axis=1)

n_subj = len(AP_theta_TMS_win)

df = pd.DataFrame({
    'subject': list(range(n_subj)) * 4,
    'value': np.concatenate([AP_theta_TMS_win, PA_theta_TMS_win,
                               AP_theta_sham_win, PA_theta_sham_win]),
    'direction': ['AP']*n_subj + ['PA']*n_subj + ['AP']*n_subj + ['PA']*n_subj,
    'condition': ['TMS']*n_subj*2 + ['Sham']*n_subj*2
})

aovrm = AnovaRM(df, depvar='value', subject='subject',
                 within=['direction', 'condition'])
res = aovrm.fit()
print(res.summary())

from scipy import stats
from statsmodels.stats.multitest import multipletests

comparisons = {
    'AP vs PA (TMS)':   (AP_theta_TMS_win,  PA_theta_TMS_win),
    'AP vs PA (Sham)':  (AP_theta_sham_win, PA_theta_sham_win),
    'AP: TMS vs Sham':  (AP_theta_TMS_win,  AP_theta_sham_win),
    'PA: TMS vs Sham':  (PA_theta_TMS_win,  PA_theta_sham_win),
}

names, tvals, pvals = [], [], []
for name, (a, b) in comparisons.items():
    t, p = stats.ttest_rel(a, b)
    names.append(name)
    tvals.append(t)
    pvals.append(p)

reject, p_adj, _, _ = multipletests(pvals, method='holm')

posthoc_df = pd.DataFrame({
    'comparison': names,
    't': tvals,
    'p_raw': pvals,
    'p_holm': p_adj,
    'significant': reject
})
print(posthoc_df)

# %% Statistics: AP vs PA baseline bias, and condition differences in transient increase
################################################

from mne.stats import permutation_cluster_1samp_test, permutation_cluster_test

# ---- time indices ----
baseline_window = (-1000, -250)   # pre-TMS/pre-array baseline, adjust as needed
baseline_idx = np.where((new_times >= baseline_window[0]) & (new_times <= baseline_window[1]))[0]

n_permutations = 20000
tail = 0  # two-tailed throughout

# %% 1) AP vs PA bias during baseline (is AP > PA before TMS/array onset?)
# ---------------------------------------------------------------

# cluster-based permutation test across the whole epoch (not just baseline window),
# to characterize where in time AP significantly exceeds PA, condition by condition
AP_minus_PA_TMS_st = AP_theta_TMS_st - PA_theta_TMS_st        # (subj, time)
AP_minus_PA_sham_st = AP_theta_sham_st - PA_theta_sham_st      # (subj, time)

T_obs_TMS, clusters_TMS, p_clusters_TMS, _ = permutation_cluster_1samp_test(
    AP_minus_PA_TMS_st, n_permutations=n_permutations, tail=tail, seed=42
)
T_obs_sham, clusters_sham, p_clusters_sham, _ = permutation_cluster_1samp_test(
    AP_minus_PA_sham_st, n_permutations=n_permutations, tail=tail, seed=42
)

print("AP vs PA cluster p-values (rFEF-TMS, full epoch):", p_clusters_TMS)
print("AP vs PA cluster p-values (Vertex-TMS, full epoch):", p_clusters_sham)

# %% 2) Condition difference in AP theta activity (rFEF-TMS vs Vertex-TMS),
#    testing whether the transient AP increase differs by condition
# ---------------------------------------------------------------
AP_diff_condition_st = AP_theta_TMS_st - AP_theta_sham_st  # (subj, time)

T_obs_cond, clusters_cond, p_clusters_cond, _ = permutation_cluster_1samp_test(
    AP_diff_condition_st, n_permutations=n_permutations, tail=tail, seed=42
)

sig_mask_cond = np.zeros(T_obs_cond.shape, dtype=bool)
for c, p in zip(clusters_cond, p_clusters_cond):
    if p <= 0.05:
        sig_mask_cond[c] = True

print("rFEF-TMS vs Vertex-TMS (AP theta activity) cluster p-values:", p_clusters_cond)

# %%
# pre-defined window based on Fig. 5c cluster (adjust range to match your actual reported window)
window = (60, 220)  # ms, matching the TMS-induced theta cluster reported in Fig. 5c
window_idx = np.where((new_times >= window[0]) & (new_times <= window[1]))[0]

AP_window_TMS = AP_theta_TMS_st[:, window_idx].mean(axis=1)
AP_window_sham = AP_theta_sham_st[:, window_idx].mean(axis=1)

t_stat, p_val = scipy.stats.ttest_rel(AP_window_TMS, AP_window_sham)
print(f"Paired t-test, AP theta activity (rFEF-TMS vs Vertex-TMS), window {window} ms:")
print(f"t({len(AP_window_TMS)-1}) = {t_stat:.3f}, p = {p_val:.4f}")

# %% 3) Same condition comparison, restricted to PA (should show no significant difference)
# ---------------------------------------------------------------
PA_diff_condition_st = PA_theta_TMS_st - PA_theta_sham_st  # (subj, time)

T_obs_cond_PA, clusters_cond_PA, p_clusters_cond_PA, _ = permutation_cluster_1samp_test(
    PA_diff_condition_st, n_permutations=n_permutations, tail=tail, seed=42
)

print("rFEF-TMS vs Vertex-TMS (PA theta activity) cluster p-values:", p_clusters_cond_PA)

# %%
