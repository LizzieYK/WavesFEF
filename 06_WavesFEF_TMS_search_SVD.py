"""
06_WavesFEF_TMS_search_SVD.py

Run SVD and save all relevant outputs

Steps
-----
1. get individual basis vectors and their projections onto cardinal coordinates (AP, IS, LR)
2. run SVD with the individual basis vectors projected onto cardinal coordinates (e.g., BasisAP, BasisIS, BasisLR)
3. run SVD with the selected basis (e.g., BasisAP)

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

# %% Set subject and condition strings, parameters, and initialize the EEG stream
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

# %% compute basis vectors
################################################

for subj,subject in enumerate(EEG_stream.p.sub_strings):

    # load real unwrapped phase data
    uphase_Cts = np.load(EEG_stream.p.output_path+subject+'_uphase_Cts.npy')
    
    bases_sb = R_TW(uphase_Cts, nBases=EEG_stream.p.nBases, bases_only=True, use_bases=None)

    print('Basis vector ranges:', bases_sb.min(0), bases_sb.max(0))
    
    # plot basis vectors
    fig_file = EEG_stream.p.imaging_path+subject+'TMS_search_real_unwrapped_phase_frequency_%.3f_to_%.3fHz_bases_%d-%d'%(EEG_stream.p.freqs[0],EEG_stream.p.freqs[-1],1,EEG_stream.p.nBases)
    phase_plot(np.exp(1j*2.0*np.pi*bases_sb),[EEG_stream.p.freqs[0],EEG_stream.p.freqs[-1]],EEG_stream.p.ld,vector_name='wave map',mag=False,figout=fig_file)
    
    # save bases: empirical individual basis vectors
    bases_fname = EEG_stream.p.output_path+ subject + '_bases_sb.npy'
    np.save(bases_fname, bases_sb)
    
    # project basis vectors onto cardinal coordinates
    
    n_sensors, nBases = bases_sb.shape

    ranges = bases_sb.max(axis=0) - bases_sb.min(axis=0)
    Rmean = float(ranges.mean())
    
    # load coordinates
    coords_df = pd.read_csv(EEG_stream.p.fb)  # "EasyCap_xyz_coordinates.csv"

    AP_coords = coords_df.T[0].to_numpy()
    IS_coords = coords_df.T[1].to_numpy()
    LR_coords = coords_df.T[2].to_numpy()

    coords = {'AP': AP_coords, 'IS': IS_coords, 'LR': LR_coords}

    modeled = []
    
    for ax in ('AP','IS','LR'):
        
        c = np.asarray(coords[ax]).astype(float)
        
        # normalize to [0,1]
        c_norm = (c - c.min()) / (c.max() - c.min())
        
        # scale to radians-like range using Rmean
        c_rad = c_norm * Rmean
        
        # SVD projection
        betas = bases_sb.T @ c_rad 
        model_ax = bases_sb @ betas

        modeled.append(model_ax)
    
    # save bases: cardinal individual basis vectors
    modeled = np.column_stack(modeled)  # shape (n_sensors, n_axes_used)
    np.save(EEG_stream.p.output_path + subject + '_bases_sb_in_cardinal_coords.npy', modeled)
    
    # plot the cardinal individual bases
    figureout = EEG_stream.p.imaging_path + subject + '_real_unwrapped_phase_frequency_%.3f_to_%.3fHz_bases_%d-%d'%(EEG_stream.p.freqs[0],EEG_stream.p.freqs[-1],1,3)
    phase_plot(np.exp(1j*2.0*np.pi*modeled),[EEG_stream.p.freqs[0],EEG_stream.p.freqs[-1]],EEG_stream.p.ld,vector_name='wave map',mag=False,figout=figureout)

    print('Saved cardinal individual bases for subject %s'%subject)
    

# %% run SVD with cardinal individual bases
###################################################

for subj,subject in enumerate(EEG_stream.p.sub_strings):
    
    # load cardinal individual bases
    bases_fname = EEG_stream.p.output_path + subject + '_bases_sb.npy'
    bases_sb = np.load(bases_fname)
    
    n_sensors, nBases = bases_sb.shape

    # load uphase data
    uphase_Cts = np.load(EEG_stream.p.output_path+subject+'_uphase_Cts.npy')
    
    # reorganize
    nCond = len(EEG_stream.p.cond_strings)
    nFreq = len(EEG_stream.p.freqs)
    nTrials = uphase_Cts.shape[0] // (nCond * nFreq)
    nSamples = uphase_Cts.shape[1]
    nSensors = uphase_Cts.shape[2]
    uphase_xfcts = uphase_Cts.reshape(nCond, nFreq, nTrials, nSamples, nSensors)

    # real value singular value decomposition
    for cond,condition in enumerate(EEG_stream.p.cond_strings):
        
        fit_fct = []
        betas_fctb = []
        models_fcts = []
        
        for fr,frequency in enumerate(EEG_stream.p.freqs):
            
            # grab uphase data
            uphase_cts = uphase_xfcts[cond, fr, :, :, :]
            # uphase_cts is a 3D array of complex values (trials, time, sensors)
            
            # real value singular value decomposition
            _,fit_ct,betas_ctb,model_cts = R_TW(uphase_cts,nBases=nBases,bases_only=False,use_bases=bases_sb)

            fit_fct.append(fit_ct)
            betas_fctb.append(betas_ctb)
            models_fcts.append(model_cts)
            
        # concatenate over freqs
        fit_fct = np.array(fit_fct)
        betas_fctb = np.array(betas_fctb)
        models_fcts = np.array(models_fcts)

        # save fit and betas
        fit_fname = EEG_stream.p.output_path + subject + '_'+condition+'_fit_fct.npy'
        betas_fname = EEG_stream.p.output_path + subject + '_'+condition+'_betas_fctb.npy'
        models_fname = EEG_stream.p.output_path + subject + '_'+condition+'_models_fcts.npy'

        np.save(fit_fname, fit_fct)
        np.save(betas_fname, betas_fctb)
        np.save(models_fname, models_fcts)

    # clean up
    del uphase_Cts
    del uphase_xfcts
    gc.collect()
    
# %% SVD with selected basis: BasisAP
###################################################

basis_idx = 0
basis_name = 'BasisAP'

for subj,subject in enumerate(EEG_stream.p.sub_strings):
    
    bases_fname = EEG_stream.p.output_path + subject + '_bases_sb_in_cardinal_coords.npy'
    bases_sb = np.load(bases_fname)
    
    # select basisAP
    bases_sb = bases_sb[:, basis_idx:basis_idx+1]
    n_sensors, nBases = bases_sb.shape

    # load uphase data
    uphase_Cts_fname = EEG_stream.p.output_path + '/' + subject + '_uphase_Cts.npy'
    uphase_Cts = np.load(uphase_Cts_fname)
    
    # reorganize
    nCond = len(EEG_stream.p.cond_strings)
    nFreq = len(EEG_stream.p.freqs)
    nTrials = uphase_Cts.shape[0] // (nCond * nFreq)
    nSamples = uphase_Cts.shape[1]
    nSensors = uphase_Cts.shape[2]
    uphase_xfcts = uphase_Cts.reshape(nCond, nFreq, nTrials, nSamples, nSensors)

    for cond,condition in enumerate(EEG_stream.p.cond_strings):
        
        fit_fct = []
        betas_fctb = []
        models_fcts = []
        
        for fr,frequency in enumerate(EEG_stream.p.freqs):
            
            # grab uphase data
            uphase_cts = uphase_xfcts[cond, fr, :, :, :]
            # uphase_cts is a 3D array of complex values (trials, time, sensors)
            
            # real value singular value decomposition
            _,fit_ct,betas_ctb,model_cts = R_TW(uphase_cts,nBases=nBases,bases_only=False,use_bases=bases_sb)
            fit_fct.append(fit_ct)
            betas_fctb.append(betas_ctb)
            models_fcts.append(model_cts)

        fit_fct = np.array(fit_fct)
        betas_fctb = np.array(betas_fctb)
        models_fcts = np.array(models_fcts)

        # save fit and betas
        fit_fname = EEG_stream.p.output_path + '/' + subject + '_' + condition + '_' + basis_name + '_fit_fct.npy'
        betas_fname = EEG_stream.p.output_path + '/' + subject + '_' + condition + '_' + basis_name + '_betas_fctb.npy'
        models_fname = EEG_stream.p.output_path + '/' + subject + '_' + condition + '_' + basis_name + '_models_fcts.npy'

        np.save(fit_fname, fit_fct)
        np.save(betas_fname, betas_fctb)
        np.save(models_fname, models_fcts)
        
    # clean up
    del uphase_Cts
    del uphase_xfcts
    gc.collect()
    
# %%
