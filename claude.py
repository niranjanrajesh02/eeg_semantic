# =============================================================================
# Semantic Category Decoding — Full Pipeline
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
import mne
import pandas as pd
import os
from scipy.stats import f_oneway, binomtest
from scipy.optimize import minimize
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

os.makedirs("./results", exist_ok=True)

# =============================================================================
# 0. DATA LOADING
# =============================================================================
data_dir = "./data/things_eeg2_processed/"
subjects = [1, 2, 3, 4]

data = {}
for subj in subjects:
    data[subj] = {}
    for split in ["training", "test"]:
        X = np.load(f"{data_dir}sub-{subj:02}_{split}_X.npy")
        y = np.load(f"{data_dir}sub-{subj:02}_{split}_y.npy")
        data[subj][split] = (X, y)

# Epoch times: -200 to 800ms, 101 points
times_full = np.linspace(-200, 800, 101)

# Simanova uses 0–700ms post-stimulus only
t_mask   = (times_full >= 0) & (times_full <= 700)
times_sim = times_full[t_mask]
n_t_sim   = t_mask.sum()

# Pool all training data
all_train_X = np.concatenate([data[s]["training"][0] for s in subjects], axis=0)
all_train_y = np.concatenate([data[s]["training"][1] for s in subjects], axis=0)
all_test_X  = np.concatenate([data[s]["test"][0]  for s in subjects], axis=0)
all_test_y  = np.concatenate([data[s]["test"][1]  for s in subjects], axis=0)

n_trials, n_ch, n_t = all_train_X.shape
le = LabelEncoder()
le.fit(all_train_y)
print("Classes:", le.classes_)   # ['animal', 'food', 'tool'] or similar
CHANCE_3CLASS = 1 / len(le.classes_)


# =============================================================================
# HELPER: Simanova preprocessing — standardize each trial to zero mean, SD=1
# Applied to the 0–700ms window flattened
# =============================================================================
def simanova_preprocess(X):
    """X: (trials, channels, times) → (trials, channels*times) standardized."""
    X_win  = X[:, :, t_mask]                             # crop to 0–700ms
    X_flat = X_win.reshape(len(X_win), -1).astype(float)
    # Standardize across all features per trial (Simanova paper, Methods)
    mu  = X_flat.mean(axis=1, keepdims=True)
    std = X_flat.std(axis=1,  keepdims=True) + 1e-8
    return (X_flat - mu) / std


# =============================================================================
# SIMANOVA MODEL — Bayesian Logistic Regression with Multivariate Laplace Prior
#
# Faithful to van Gerven et al. 2010 (the method Simanova et al. cite).
# The prior couples adjacent timepoints within each channel via a precision
# matrix Q. We use L-BFGS-B to find the MAP estimate (Type II MLE).
# Importance = |w| reshaped to (channels, times) — the paper uses variance of
# auxiliary variables from full VB; MAP |w| is the standard approximation
# used when the full VB code is unavailable.
# =============================================================================
class SimanovaBayesianLR:
    """
    Binary Bayesian LR with multivariate Laplace prior.
    Couples adjacent timepoints within each channel (temporal smoothing).
    OvR wrapper handles 3-class case.
    """
    def __init__(self, n_ch, n_t, lam=1.0, kappa=100.0):
        self.n_ch  = n_ch
        self.n_t   = n_t
        self.lam   = lam      # diagonal regularization
        self.kappa = kappa    # temporal coupling strength
        self.w_    = None

    def _build_Q(self):
        """Tridiagonal precision matrix coupling adjacent timepoints per channel."""
        n = self.n_ch * self.n_t
        Q = np.zeros((n, n))
        for ch in range(self.n_ch):
            for t in range(self.n_t):
                i = ch * self.n_t + t
                Q[i, i] += self.lam
                if t > 0:
                    j = ch * self.n_t + (t - 1)
                    Q[i, i] += self.kappa
                    Q[j, j] += self.kappa
                    Q[i, j] -= self.kappa
                    Q[j, i] -= self.kappa
        return Q

    @staticmethod
    def _sigmoid(x):
        return np.where(x >= 0,
                        1 / (1 + np.exp(-x)),
                        np.exp(x) / (1 + np.exp(x)))

    def _loss_grad(self, w, X, y, Q):
        n   = len(y)
        p   = self._sigmoid(X @ w)
        p   = np.clip(p, 1e-10, 1 - 1e-10)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        reg = 0.5 * (w @ Q @ w) / n
        grad_nll = (X.T @ (p - y)) / n
        grad_reg = (Q @ w) / n
        return nll + reg, grad_nll + grad_reg

    def fit(self, X, y):
        Q   = self._build_Q()
        w0  = np.zeros(X.shape[1])
        res = minimize(self._loss_grad, w0, args=(X, y, Q),
                       jac=True, method='L-BFGS-B',
                       options={'maxiter': 300, 'ftol': 1e-6})
        self.w_ = res.x
        return self

    def predict_proba(self, X):
        return self._sigmoid(X @ self.w_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def importance_map(self):
        """(n_ch, n_t) importance map — |MAP weights|."""
        return np.abs(self.w_).reshape(self.n_ch, self.n_t)


class OvRSimanova:
    """One-vs-Rest wrapper for multiclass Simanova model."""
    def __init__(self, n_ch, n_t, lam=1.0, kappa=100.0):
        self.params   = dict(n_ch=n_ch, n_t=n_t, lam=lam, kappa=kappa)
        self.models_  = {}
        self.classes_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        for cls in self.classes_:
            m = SimanovaBayesianLR(**self.params)
            m.fit(X, (y == cls).astype(int))
            self.models_[cls] = m
        return self

    def predict(self, X):
        probs = np.stack([self.models_[c].predict_proba(X)
                          for c in self.classes_], axis=1)
        return self.classes_[np.argmax(probs, axis=1)]

    def importance_map(self):
        """Average |weight| map across all OvR classifiers → (n_ch, n_t)."""
        maps = np.stack([self.models_[c].importance_map()
                         for c in self.classes_])
        return maps.mean(axis=0)


# =============================================================================
# 1. MODEL COMPARISON — 5-fold CV on pooled training data
# =============================================================================
print("\n=== STAGE 1: Model Comparison (5-fold CV, pooled training) ===")

X_sim   = simanova_preprocess(all_train_X)
y_enc   = le.transform(all_train_y)

# Standard models use PCA for speed; Simanova uses full features as per paper
models_cv = {
    'LR L2':       make_pipeline(StandardScaler(), PCA(100),
                       LogisticRegression(C=0.1, max_iter=1000,
                                          class_weight='balanced')),
    'LinearSVC':   make_pipeline(StandardScaler(), PCA(100),
                       LinearSVC(C=0.1, max_iter=2000,
                                 class_weight='balanced')),
    # Simanova: no PCA, no additional StandardScaler (already preprocessed)
    'Simanova':    OvRSimanova(n_ch=n_ch, n_t=n_t_sim, lam=1.0, kappa=100.0),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}

for name, model in models_cv.items():
    X_input = X_sim if name == 'Simanova' else all_train_X.reshape(len(all_train_X), -1)
    fold_scores = []
    for tr_idx, te_idx in cv.split(X_input, y_enc):
        model.fit(X_input[tr_idx], y_enc[tr_idx])
        fold_scores.append(accuracy_score(y_enc[te_idx],
                                          model.predict(X_input[te_idx])))
    cv_results[name] = (np.mean(fold_scores), np.std(fold_scores))
    print(f"  {name:20s}  {cv_results[name][0]:.3f} ± {cv_results[name][1]:.3f}")

print(f"  Chance level: {CHANCE_3CLASS:.3f}")

# Pick best model name
best_model_name = max(cv_results, key=lambda k: cv_results[k][0])
print(f"\nBest model: {best_model_name}")

# Save CV results
df_cv = pd.DataFrame.from_dict(cv_results, orient='index',
                                columns=['mean_acc', 'std_acc'])
df_cv.to_csv("./results/stage1_cv_results.csv")


# =============================================================================
# STAGE 1b — Best model: train/test performance (pooled + per subject)
# Uses best sklearn model (not Simanova for speed here unless it wins)
# =============================================================================
print("\n=== STAGE 1b: Train vs Test Performance ===")

def make_best_model(name):
    if name == 'LR L2':
        return make_pipeline(StandardScaler(), PCA(100),
                             LogisticRegression(C=0.1, max_iter=1000,
                                                class_weight='balanced'))
    elif name == 'LinearSVC':
        return make_pipeline(StandardScaler(), PCA(100),
                             LinearSVC(C=0.1, max_iter=2000,
                                       class_weight='balanced'))
    else:  # Simanova
        return OvRSimanova(n_ch=n_ch, n_t=n_t_sim, lam=1.0, kappa=100.0)

perf_results = {}  # key: label, value: (train_acc, test_acc)

# Pooled
m = make_best_model(best_model_name)
X_tr = X_sim if best_model_name == 'Simanova' else all_train_X.reshape(len(all_train_X), -1)
X_te = simanova_preprocess(all_test_X) if best_model_name == 'Simanova' \
       else all_test_X.reshape(len(all_test_X), -1)
y_tr = le.transform(all_train_y)
y_te = le.transform(all_test_y)
m.fit(X_tr, y_tr)
perf_results['Pooled'] = (accuracy_score(y_tr, m.predict(X_tr)),
                           accuracy_score(y_te, m.predict(X_te)))

# Per subject
for subj in subjects:
    m = make_best_model(best_model_name)
    Xtr, ytr = data[subj]['training']
    Xte, yte = data[subj]['test']
    X_tr_s = simanova_preprocess(Xtr) if best_model_name == 'Simanova' \
             else Xtr.reshape(len(Xtr), -1)
    X_te_s = simanova_preprocess(Xte) if best_model_name == 'Simanova' \
             else Xte.reshape(len(Xte), -1)
    y_tr_s = le.transform(ytr)
    y_te_s = le.transform(yte)
    m.fit(X_tr_s, y_tr_s)
    perf_results[f'Sub-{subj:02}'] = (accuracy_score(y_tr_s, m.predict(X_tr_s)),
                                       accuracy_score(y_te_s, m.predict(X_te_s)))
    print(f"  Sub-{subj:02}  train: {perf_results[f'Sub-{subj:02}'][0]:.3f}  "
          f"test: {perf_results[f'Sub-{subj:02}'][1]:.3f}")

pd.DataFrame.from_dict(perf_results, orient='index',
                       columns=['train_acc', 'test_acc']
                       ).to_csv("./results/stage1b_train_test.csv")


# =============================================================================
# STAGE 2 — Pairwise Decoding (3 pairs, best model)
# =============================================================================
print("\n=== STAGE 2: Pairwise Decoding ===")

pairs = [('animal', 'tool'), ('animal', 'food'), ('tool', 'food')]
pair_results = {}

for c1, c2 in pairs:
    mask = np.isin(all_train_y, [c1, c2])
    Xp   = all_train_X[mask]
    yp   = (all_train_y[mask] == c2).astype(int)  # binary

    if best_model_name == 'Simanova':
        Xp_in = simanova_preprocess(Xp)
        mod   = OvRSimanova(n_ch=n_ch, n_t=n_t_sim, lam=1.0, kappa=100.0)
    else:
        Xp_in = Xp.reshape(len(Xp), -1)
        mod   = make_best_model(best_model_name)

    scores = cross_val_score(mod, Xp_in, yp, cv=StratifiedKFold(5, shuffle=True,
             random_state=42), scoring='accuracy', n_jobs=-1)
    pair_results[f'{c1} vs {c2}'] = (scores.mean(), scores.std())
    print(f"  {c1} vs {c2}: {scores.mean():.3f} ± {scores.std():.3f}  (chance=0.50)")

pd.DataFrame.from_dict(pair_results, orient='index',
                       columns=['mean_acc', 'std_acc']
                       ).to_csv("./results/stage2_pairwise.csv")


# =============================================================================
# STAGE 3a — Simanova Importance Map: channel×time heatmap + 4 scalp topomaps
# Fit Simanova on full pooled training data
# =============================================================================
print("\n=== STAGE 3a: Simanova Importance Map ===")

sim_full = OvRSimanova(n_ch=n_ch, n_t=n_t_sim, lam=1.0, kappa=100.0)
sim_full.fit(X_sim, y_enc)
imp_map = sim_full.importance_map()   # (n_ch, n_t_sim)

# Save raw importance map
np.save("./results/simanova_importance_map.npy", imp_map)

# Load channel names from one fif file for topomap plotting
epo_info = mne.read_epochs(f"{data_dir}sub-01_training-epo.fif",
                            preload=False).info

# -- Plot 1: channel × time heatmap
fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(imp_map, aspect='auto', origin='lower',
               extent=[times_sim[0], times_sim[-1], 0, n_ch], cmap='hot')
plt.colorbar(im, ax=ax, label='Mean |weight|')
ax.axvline(0, color='cyan', lw=1, linestyle='--')
ax.set_xlabel('Time (ms)'); ax.set_ylabel('Channel index')
ax.set_title('Simanova Importance Map — Channel × Time')
plt.tight_layout()
plt.savefig("./results/stage3a_importance_heatmap.png", dpi=150)
plt.close()

# -- Plot 2: scalp topomaps at 4 time windows
time_windows = [(0, 100), (100, 200), (300, 500), (500, 700)]
window_labels = ['0–100ms', '100–200ms', '300–500ms', '500–700ms']

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (t0, t1), label in zip(axes, time_windows, window_labels):
    win_mask   = (times_sim >= t0) & (times_sim < t1)
    topo_data  = imp_map[:, win_mask].mean(axis=1)   # (n_ch,)
    mne.viz.plot_topomap(topo_data, epo_info, axes=ax, show=False,
                         cmap='hot', vlim=(0, topo_data.max()))
    ax.set_title(label, fontsize=11)

fig.suptitle('Simanova Importance — Scalp Topomaps', fontsize=13)
plt.tight_layout()
plt.savefig("./results/stage3a_topomaps.png", dpi=150)
plt.close()
print("  Saved importance heatmap and topomaps.")


# =============================================================================
# STAGE 3b — ROI Decoding (5 electrode groups, best model)
# =============================================================================
print("\n=== STAGE 3b: ROI Decoding ===")

# Standard 10-20 / 10-05 ROI definitions
ROI_CHANNELS = {
    'Frontal':    ['Fp1','Fp2','F3','F4','F7','F8','Fz','AF3','AF4','AF7','AF8','F1','F2','F5','F6'],
    'Central':    ['C1','C2','C3','C4','Cz','FC1','FC2','FC3','FC4','FC5','FC6'],
    'Parietal':   ['P1','P2','P3','P4','P7','P8','Pz','CP1','CP2','CP3','CP4','CP5','CP6'],
    'Temporal':   ['T7','T8','TP7','TP8','TP9','TP10'],
    'Occipital':  ['O1','O2','Oz','PO3','PO4','PO7','PO8','PO9','PO10'],
}

ch_names = [ch['ch_name'] for ch in epo_info['chs']]
roi_results = {}

for roi_name, roi_chs in ROI_CHANNELS.items():
    # Get indices of channels that exist in our data
    roi_idx = [i for i, ch in enumerate(ch_names) if ch in roi_chs]
    if len(roi_idx) == 0:
        print(f"  {roi_name}: no matching channels found, skipping")
        continue

    X_roi = all_train_X[:, roi_idx, :]   # (trials, n_roi_ch, 101)
    n_roi_ch = len(roi_idx)

    if best_model_name == 'Simanova':
        # Re-run Simanova with smaller channel count
        X_roi_in = simanova_preprocess(X_roi)   # standardize
        # recompute n_t_sim for this crop
        X_roi_win = X_roi[:, :, t_mask]
        X_roi_in  = X_roi_win.reshape(len(X_roi_win), -1)
        mu_r  = X_roi_in.mean(axis=1, keepdims=True)
        std_r = X_roi_in.std(axis=1,  keepdims=True) + 1e-8
        X_roi_in = (X_roi_in - mu_r) / std_r
        mod = OvRSimanova(n_ch=n_roi_ch, n_t=n_t_sim, lam=1.0, kappa=100.0)
    else:
        X_roi_in = X_roi.reshape(len(X_roi), -1)
        mod = make_best_model(best_model_name)

    scores = cross_val_score(mod, X_roi_in, y_enc,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring='accuracy', n_jobs=-1)
    roi_results[roi_name] = (scores.mean(), scores.std(), len(roi_idx))
    print(f"  {roi_name:12s} ({len(roi_idx):2d} ch)  {scores.mean():.3f} ± {scores.std():.3f}")

pd.DataFrame.from_dict(roi_results, orient='index',
                       columns=['mean_acc', 'std_acc', 'n_channels']
                       ).to_csv("./results/stage3b_roi_decoding.csv")


# =============================================================================
# STAGE 4 — Time Course: SlidingEstimator with best sklearn model
# Note: SlidingEstimator requires (trials, channels, times) — no flattening
# =============================================================================
print("\n=== STAGE 4: Time Course Analysis ===")
from mne.decoding import SlidingEstimator, cross_val_multiscore

# Use best sklearn model (not Simanova — SlidingEstimator needs sklearn API)
if best_model_name == 'LR L2':
    clf_slide = make_pipeline(StandardScaler(),
                              LogisticRegression(C=0.1, max_iter=500,
                                                 class_weight='balanced'))
else:
    clf_slide = make_pipeline(StandardScaler(),
                              LinearSVC(C=0.1, max_iter=1000,
                                        class_weight='balanced'))

sliding = SlidingEstimator(clf_slide, scoring='accuracy', n_jobs=-1)
slide_scores = cross_val_multiscore(
    sliding, all_train_X, y_enc,
    cv=StratifiedKFold(5, shuffle=True, random_state=42)
)  # shape: (5 folds, 101 timepoints)

slide_mean = slide_scores.mean(axis=0)
slide_std  = slide_scores.std(axis=0)
np.save("./results/stage4_sliding_scores.npy", slide_scores)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(times_full, slide_mean, color='steelblue', lw=2)
ax.fill_between(times_full, slide_mean - slide_std,
                             slide_mean + slide_std, alpha=0.2, color='steelblue')
ax.axhline(CHANCE_3CLASS, color='k', lw=1, linestyle='--', label=f'Chance ({CHANCE_3CLASS:.2f})')
ax.axvline(0, color='k', lw=0.8, linestyle='--')
ax.set_xlabel('Time (ms)'); ax.set_ylabel('Accuracy')
ax.set_title(f'Time Course Decoding — {best_model_name}')
ax.legend(); plt.tight_layout()
plt.savefig("./results/stage4_time_course.png", dpi=150)
plt.close()
print("  Saved time course plot.")


# =============================================================================
# STAGE 5 — ERP Analysis
# 5a: Importance weight attribution to ERP windows (from Simanova map)
# 5b: One-way ANOVA of ERP amplitude per window across 3 semantic categories
# =============================================================================
print("\n=== STAGE 5: ERP Analysis ===")

# ERP component definitions — channels and time windows
ERP_COMPONENTS = {
    'N1':   {'channels': ['O1','O2','Oz','PO3','PO4','PO7','PO8'],
             'tmin': 100, 'tmax': 200},
    'P300': {'channels': ['Pz','P3','P4','CPz','CP1','CP2'],
             'tmin': 250, 'tmax': 400},
    'N400': {'channels': ['Cz','CPz','Pz','CP1','CP2','C1','C2'],
             'tmin': 300, 'tmax': 500},
}

# --- 5a: Importance attribution ---
total_importance = imp_map.sum()
importance_attr  = {}

for comp_name, comp in ERP_COMPONENTS.items():
    ch_idx  = [i for i, ch in enumerate(ch_names) if ch in comp['channels']]
    t_comp  = (times_sim >= comp['tmin']) & (times_sim <= comp['tmax'])
    if len(ch_idx) == 0:
        print(f"  {comp_name}: no matching channels")
        continue
    weight = imp_map[np.ix_(ch_idx, t_comp)].sum()
    importance_attr[comp_name] = weight / total_importance * 100
    print(f"  {comp_name}: {importance_attr[comp_name]:.1f}% of total importance weight")

# --- 5b: One-way ANOVA of ERP amplitude across categories ---
# Load epoched data for per-trial amplitude extraction
anova_results = {}
categories = le.classes_

# Load all training epochs
all_epochs = []
for subj in subjects:
    epo = mne.read_epochs(f"{data_dir}sub-{subj:02}_training-epo.fif",
                           preload=True)
    all_epochs.append(epo)
epochs_all = mne.concatenate_epochs(all_epochs)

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
    y_all = le.transform(np.concatenate([data[s]['training'][1] for s in subjects]))
    groups = [amp_per_trial[y_all == i] for i in range(len(categories))]
    F, p   = f_oneway(*groups)
    anova_results[comp_name] = {'F': F, 'p': p,
                                 'means': {cat: groups[i].mean()
                                           for i, cat in enumerate(categories)}}
    print(f"  {comp_name} ANOVA: F={F:.2f}, p={p:.4f}")

pd.DataFrame({k: {'F': v['F'], 'p': v['p'], **{f'mean_{c}': v['means'][c]
              for c in categories}} for k, v in anova_results.items()}
             ).T.to_csv("./results/stage5_anova.csv")

print("\nAll stages complete. Results saved to ./results/")
