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


clf_slide = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.1, max_iter=500,
                                                class_weight='balanced'))

train_X_p = simanova_preprocess(all_train_X)
le = LabelEncoder()
y_enc = le.fit_transform(all_train_y)



sliding = SlidingEstimator(clf_slide, scoring='accuracy', n_jobs=-1, allow_2d=True)
slide_scores = cross_val_multiscore(
    sliding, train_X_p, y_enc,
    cv=StratifiedKFold(5, shuffle=True, random_state=42)
)  # shape: (5 folds, 101 timepoints)

print("Sliding estimator scores (mean ± std across folds):")
for t, time in enumerate(times_full):
    scores = slide_scores[:, t]
    print(f"  Time {time:6.1f} ms: {scores.mean():.3f} ± {scores.std():.3f}")
np.save(f"{results_path}timecourse_sliding_scores.npy", slide_scores)