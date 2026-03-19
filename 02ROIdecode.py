import numpy as np
import os
import mne
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from my_utils.preprocessing import simanova_preprocess
from my_utils.simanova import SimanovaBayesianLR, OvRSimanova
import pandas as pd



data_dir = "./data/things_eeg2_processed/"
subjects=[1,2,3,4]
splits = ["training", "test"]

results_path = './results/'
os.makedirs(results_path, exist_ok=True)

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

# concatenate all data
all_train_X = np.concatenate([data[s]["training"][0] for s in subjects], axis=0)
all_train_y = np.concatenate([data[s]["training"][1] for s in subjects], axis=0)
all_test_X  = np.concatenate([data[s]["test"][0]  for s in subjects], axis=0)
all_test_y  = np.concatenate([data[s]["test"][1]  for s in subjects], axis=0)

n_trials, n_ch, n_t = all_train_X.shape
print(f"Number of trials: {n_trials}, Number of channels: {n_ch}, Number of time points: {n_t}")





epo_info = mne.read_epochs(f"{data_dir}sub-01_training-epo.fif",
                            preload=False).info


# Standard 10-20 / 10-05 ROI definitions
ROI_CHANNELS = {
    'Frontal':        ['Fp1','Fp2','F3','F4','F7','F8','F1','F2','F5','F6',
                       'AF3','AF4','AF7','AF8','AFz'],           # 15 ch
    'Fronto-central': ['FC1','FC2','FC3','FC4','FC5','FC6','FCz',
                       'FT7','FT8','FT9','FT10'],                # 11 ch
    'Central':        ['C1','C2','C3','C4','C5','C6','Cz'],      # 7 ch
    'Parietal':       ['P1','P2','P3','P4','P5','P6','P7','P8','Pz',
                       'CP1','CP2','CP3','CP4','CP5','CP6','CPz',
                       'TP7','TP8','TP9','TP10'],                 # 20 ch
    'Occipital':      ['O1','O2','Oz','PO3','PO4','PO7','PO8','POz'],  # 8 ch
}

ch_names = [ch['ch_name'] for ch in epo_info['chs']]
roi_results = {}

for roi_name, roi_chs in ROI_CHANNELS.items():
    # Get indices of channels that exist in our data
    roi_idx = [i for i, ch in enumerate(ch_names) if ch in roi_chs]
    if len(roi_idx) == 0:
        print(f"  {roi_name}: no matching channels found, skipping")
        continue
    n_roi_ch = len(roi_idx)
    print(f"  {roi_name:12s} (N={n_roi_ch} ch) ... ")

    X_roi = all_train_X[:, roi_idx, :]   # (trials, n_roi_ch, 101)
    X_roi_p = simanova_preprocess(X_roi)        # standardize

    le = LabelEncoder()
    y_enc = le.fit_transform(all_train_y)

    mod = OvRSimanova(n_ch=n_roi_ch, n_t=n_t, lam=1.0, kappa=100.0)
    

    scores = cross_val_score(mod, X_roi_p, y_enc,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring='accuracy', n_jobs=-1)
    roi_results[roi_name] = (scores.mean(), scores.std(), len(roi_idx))
    print(f"  {roi_name:12s} ({len(roi_idx):2d} ch)  {scores.mean():.3f} ± {scores.std():.3f}")


    roi_results_df = pd.DataFrame.from_dict(roi_results, orient='index',
                                            columns=['mean_acc', 'std_acc', 'n_ch'])
    roi_results_df.to_csv(f"{results_path}roi_decoding_results.csv")


