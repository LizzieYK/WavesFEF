# WavesFEF: Traveling Waves Analysis of TMS-EEG Data

## Overview

This repository contains the full analysis pipeline used to investigate **TMS-induced traveling waves in EEG data**. See bioRxiv paper for detailed description: https://doi.org/10.64898/2026.03.16.712044

The code supports TMS-EEG preprocessing, time-frequency decomposition (wavelet), and singular-value-decomposition(SVD)-based traveling waves analysis, visualization of results corresponding to the figures reported in the manuscript.

This repository is intended to ensure computational reproducibility of the analyses presented in the associated publication.

---

## Key Features

* EEG preprocessing pipeline for TMS-EEG data
* Wavelet-based time-frequency analysis (CPU or GPU implementations)
* Extraction and analysis of traveling wave dynamics
* Generation of publication figures

---

## Requirements

This project requires the following Python libraries:
* Data manipulation: numpy, pandas
* Scientific computing: scipy, statsmodels
* EEG/MEG analysis: mne
* Plotting and visualization: matplotlib, mpl_toolkits, skimage
* File handling & utilities: os, sys, csv, pickle, IPython.display

---

## Configuration

All paths and dataset-specific parameters are defined in:

```
config.py
```

Before running the pipeline, update:

* `wdir`: working directory
* `data_path`, `raw_path`, `preproc_path`: data locations
* Subject IDs and experimental conditions

⚠️ The current configuration contains **hardcoded local paths** and must be adapted to your environment.

---

## Data Organization

The pipeline expects the following structure:

```
Data/
├── Raw/
├── preproc/
├── metadata/
```

Ensure that subject identifiers and condition labels match those defined in `config.py`.

---

## Analysis Pipeline

The workflow follows these main steps:

### 1. Preprocessing

```
00_WavesFEF_preproc_prep.py
01_WavesFEF_preproc_block.py
02_WavesFEF_prep_Xcts_metadata.py
03_WavesFEF_coordinates_converter.py
04_WavesFEF_make_edge_list_slider3D.py
```

* Data cleaning and preprocessing
* Preparation for time-frequency and traveling wave analysis

---

### 2. Wavelet Analysis

```
05_WavesFEF_TMS_search_wavelet.py
```

* Computes time-frequency representations
* Supports:

  * CPU version (`wavelet_sans_cupy.py`)
  * GPU version (`wavelet_with_cupy.py`)

---

### 3. Traveling Wave Analysis

```
06_WavesFEF_TMS_search_SVD.py
```

* Runs Singular Value Decomposition to extract spatial basis vectors
* Extracts traveling wave dynamics

---

### 4. Visualization and Figures

Main figures:

```
07_WavesFEF_TMS_search_plot_Fig2ABC.py
08_WavesFEF_TMS_search_plot_Fig3AB.py
09_WavesFEF_TMS_search_plot_Fig4AB.py
10_WavesFEF_TMS_search_plot_Fig5ABC.py
10_WavesFEF_TMS_search_plot_Fig5ABC_alpha.py
10_WavesFEF_TMS_search_plot_Fig5ABC_preTMS.py
11_WavesFEF_TMS_search_plot_Fig6ABC.py
```

Supplementary figures:

```
12_WavesFEF_TMS_search_plot_SuppFigs15.py
13_WavesFEF_TMS_search_plot_SuppFigs78.py
14_WavesFEF_TMS_search_plot_SuppFigs246.py
```

---

## Citation

If you use this code, please cite:

```
Kong, Y., Petras, K., Marque, P., VanRullen, R., Alexander, D. M., & Dugué, L. (2026). Traveling waves support rhythmic attentional search. bioRxiv, 2026-03.
```

---

## License

