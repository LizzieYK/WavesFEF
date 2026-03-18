"""
03_WavesFEF_coordinates_converter.py

Convert EEG channel coordinate file (.sfp) to TMS search CSV format
and compare channel lists.

Author: Yue Kong
"""

# %% import libraries
################################################################
import numpy as np
import csv

# %% input and output file names
fname = "59ChannelsDigitLocFile.sfp"
csv_file = "TMS_search_xyz_coordinates.csv"

# Load labels as strings and numerical values as floats
labels, data = np.genfromtxt(fname, dtype=str, usecols=(0)), np.genfromtxt(fname, dtype=float, usecols=(1, 2, 3))

print("Labels:", labels)
print("Data:\n", data)

F1 = data.copy()
F2 = np.zeros_like(F1)

# Rearrange columns according to the required format
F2[:,2] = F1[:,0]
F2[:,0] = -F1[:,1]
F2[:,1] = F1[:,2]

header = ''
for i in range(0, len(labels)):
    header += '%s'%labels[i] + ','
header = header[:-1]

F2_Transpose = F2.T

# write to csv file
with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file, quoting=csv.QUOTE_NONE, delimiter=',')
    
    # Write header with single quotes around labels
    quoted_labels = [f"'{label}'" for label in labels]
    writer.writerow(quoted_labels)

    # Write data without quotes
    writer.writerows(F2.T)

print(f"Data has been written to {csv_file} in the required format.")
