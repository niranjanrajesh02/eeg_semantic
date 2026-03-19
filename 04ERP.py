import numpy as np
import os
import mne
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
import pandas as pd
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from my_utils.preprocessing import simanova_preprocess
from scipy.stats import f_oneway



data_dir = "./data/things_eeg2_processed/"
subjects=[1,2,3,4]
splits = ["training", "test"]

results_path = './results/'

def load_data(subject, split):
    X = np.load(f"{data_dir}sub-{subject:02}_{split}_X.npy")
    y = np.load(f"{data_dir}sub-{subject:02}_{split}_y.npy")
    return X, y

data = {}
for subject in subjects:
    data[subject] = {}
    for split in splits:
        X, y = load_data(subject, split)
        data[subject][split] = (X, y)

times_full = np.linspace(-200, 800, 101)

all_train_y = np.concatenate([data[s]["training"][1] for s in subjects], axis=0)



clf_slide = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.1, max_iter=500,
                                                class_weight='balanced'))

le = LabelEncoder()
le.fit(all_train_y)


ERP_COMPONENTS = {
    'N1':   {'channels': ['O1','O2','Oz','PO3','PO4','PO7','PO8'],
             'tmin': 100, 'tmax': 200},
    'P300': {'channels': ['Pz','P3','P4','CPz','CP1','CP2'],
             'tmin': 250, 'tmax': 400},
    'N400': {'channels': ['Cz','CPz','Pz','CP1','CP2','C1','C2'],
             'tmin': 300, 'tmax': 500},
}





anova_results = {}
categories = le.classes_

# Load all training epochs
all_epochs = []
for subj in subjects:
    epo = mne.read_epochs(f"{data_dir}sub-{subj:02}_training-epo.fif",
                           preload=True)
    all_epochs.append(epo)
epochs_all = mne.concatenate_epochs(all_epochs)
event_id_map = epochs_all.event_id   # {'animal': 1, 'food': 2, 'tool': 3}
reverse_map  = {v: k for k, v in event_id_map.items()}
event_codes   = epochs_all.events[:, 2]  
y_str         = np.array([reverse_map[code] for code in event_codes])
y_epochs = le.transform(y_str)

for comp_name, comp in ERP_COMPONENTS.items():
    ch_idx = [epochs_all.ch_names.index(ch)
               for ch in comp['channels'] if ch in epochs_all.ch_names]
    if len(ch_idx) == 0:
        continue
    t_idx  = np.where((epochs_all.times * 1000 >= comp['tmin']) &
                       (epochs_all.times * 1000 <= comp['tmax']))[0]

    # Mean amplitude per trial in this window (µV)
    amp_per_trial = epochs_all.get_data()[:, ch_idx, :][:, :, t_idx].mean(axis=(1, 2)) * 1e6

    group_amps = [amp_per_trial[epochs_all.metadata is not None and
                  np.array(epochs_all.events[:, 2]) == i]
                  for i in range(3)]  # placeholder — adjust to your event coding

    # Better: split by y labels
    groups = [amp_per_trial[y_epochs == i] for i in range(len(categories))]
    F, p   = f_oneway(*groups)
    anova_results[comp_name] = {'F': F, 'p': p,
                                 'means': {cat: groups[i].mean()
                                           for i, cat in enumerate(categories)}}
    print(f"  {comp_name} ANOVA: F={F:.2f}, p={p:.4f}")

pd.DataFrame({k: {'F': v['F'], 'p': v['p'], **{f'mean_{c}': v['means'][c]
              for c in categories}} for k, v in anova_results.items()}
             ).T.to_csv("./results/stage5_anova.csv")