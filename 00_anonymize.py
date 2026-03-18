# %%
'''''
import random
import string

subjects = ['AAB', 'BZ', 'CD', 'DM', 'FN',
            'JS', 'LB', 'LRM', 'MG', 'MR',
            'PA', 'PE', 'PM', 'RV', 'SP', 'VG']

def generate_id(existing_ids):
    while True:
        new_id = ''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(6))
        if new_id not in existing_ids:
            return new_id

mapping = {}
used_ids = set()

for subj in subjects:
    anon_id = generate_id(used_ids)
    mapping[subj] = anon_id
    used_ids.add(anon_id)

print(mapping)

# %%

import csv
with open('subject_mapping.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['original_id', 'anon_id'])
    for k, v in mapping.items():
        writer.writerow([k, v])
'''

# %%
import os
import pandas as pd

folder_path = "/home/ykong/WavesFEF_public/Code/output/"

mapping = pd.read_csv('subject_mapping.csv').set_index('original_id')['anon_id'].to_dict()

for filename in os.listdir(folder_path):
    for original, anon in mapping.items():
        if original in filename:
            new_filename = filename.replace(original, anon)
            os.rename(
                os.path.join(folder_path, filename),
                os.path.join(folder_path, new_filename)
            )
            break
        