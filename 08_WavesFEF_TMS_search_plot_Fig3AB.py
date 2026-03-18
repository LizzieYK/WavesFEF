"""
08_WavesFEF_TMS_search_plot_Fig3AB.py

Plot figures for basis vectors and variance explained

ATTENTION: only plot basis vectors on a local machine

Author: Yue Kong
"""

# %% Imports
################################################

import numpy as np

from make_wavelet import *
from WavesFEF_helpers import *
from fEM_input_classes import *

from config import subjects, conditions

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

# %% Figure 3A: basis vectors
###################################################

# load basis vectors you want to plot
bases_fname = EEG_stream.p.output_path+'AllSubjects_uphase_bases_sb_in_cardinal_coords.npy'
bases_sb = np.load(bases_fname)

fig_file = EEG_stream.p.imaging_path+'AllSubjects_uphase_bases_sb_in_cardinal_coords.png'
axtitles = []
for b in range(EEG_stream.p.nBases):
    axtitles += ['Wave map %d'%(b+1)]
phi_CS = plot_interpolated_object_and_phases_from_complex_basis(fig_file,np.exp(1j*2.0*np.pi*bases_sb).T[np.newaxis],EEG_stream.p.ld,EEG_stream.p.ld,'hsv',0.4,axtitles,dpi=600,opacity=1.0)


# %% Figure 3B: violin plot

# variance explained plots for each subject
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# load data: variance_explained_cardinal_individual_basisfunctions.csv
df_wide = pd.read_csv("variance_explained_cardinal_individual_basisfunctions.csv")

bases_list = ["Basis AP","Basis IS","Basis LR"]

df_long = df_wide.reset_index().melt(
    id_vars=["index", "total_variance"],
    value_vars=bases_list,
    var_name="PC_rank",
    value_name="variance_explained"
).rename(columns={"index": "participant"})

# --- Style settings ---
sns.set_theme(style="white", context="paper")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
})

# --- Figure ---
fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=600)

sns.violinplot(
    data=df_long,
    x="PC_rank",
    y="variance_explained",
    inner="box",          # shows median + IQR
    linewidth=0.8,
    cut=0,
    facecolor="#70A1F0", #"lightgray",
    edgecolor="gray",
    ax=ax
)

# Overlay individual points
sns.stripplot(
    data=df_long,
    x="PC_rank",
    y="variance_explained",
    color="#16214C",
    size=3,
    jitter=0.15,
    alpha=0.7,
    ax=ax
)

# Labels
ax.set_xlabel("Basis vectors")
ax.set_ylabel("Variance explained (%)")
ax.set_title("Variance explained by individual cardinal basis functions", pad=6)

# --- Set y-axis limits ---
ax.set_ylim(15, 85)

# --- Major and minor ticks ---
ax.yaxis.set_major_locator(MultipleLocator(20))
ax.yaxis.set_minor_locator(MultipleLocator(10))

# --- Turn on ticks on left side only ---
ax.yaxis.set_ticks_position('left')
ax.xaxis.set_ticks_position('bottom')

# --- Style ticks ---
ax.tick_params(
    axis="y",
    which="major",
    direction="out",
    length=4,
    width=0.8,
    labelsize=8,      # ensures tick labels are visible
    colors='black'
)
ax.tick_params(
    axis="y",
    which="minor",
    direction="out",
    length=2,
    width=0.6,
    colors='black'
)
ax.tick_params(
    axis="x",
    which="both",
    direction="out",
    length=4,
    width=0.8,
    labelsize=8,
    colors='black'
)

# --- Re-enable y-axis labels (they might be hidden by despine) ---
ax.yaxis.set_tick_params(labelleft=True)
# Clean spines
sns.despine(ax=ax)

# Tight layout
plt.tight_layout()

# Save high-quality outputs
plt.savefig("Figures/Fig3B_variance_explained_violin.png", dpi=600, bbox_inches="tight")
plt.savefig("Figures/Fig3B_variance_explained_violin.svg", bbox_inches="tight")
plt.show()

# %%
