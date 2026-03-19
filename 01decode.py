import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
from my_utils.preprocessing import simanova_preprocess
from my_utils.simanova import SimanovaBayesianLR, OvRSimanova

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


# compare models on all subjects pooled train data
def model_comparison():
    all_train_X_p = simanova_preprocess(all_train_X)
    le = LabelEncoder()
    all_train_y_enc = le.fit_transform(all_train_y)
    CHANCE_3CLASS = 1 / len(le.classes_)
    models_cv = {
        'Simanova':    OvRSimanova(n_ch=n_ch, n_t=n_t, lam=1.0, kappa=100.0),
        'LR L2':       make_pipeline(
                        LogisticRegression(C=0.1, max_iter=1000,
                                            class_weight='balanced')),
        'LinearSVC':   make_pipeline(
                        LinearSVC(C=0.1, max_iter=2000,
                                    class_weight='balanced')),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}

    for name, model in models_cv.items():
        print("Fitting model:", name)
        scores = cross_val_score(model, all_train_X_p, all_train_y_enc,
                                 cv=cv, scoring='accuracy', n_jobs=-1)
        cv_results[name] = (np.mean(scores), np.std(scores))

        df_cv = pd.DataFrame.from_dict(cv_results, orient='index',
                                    columns=['mean_acc', 'std_acc'])
        df_cv.to_csv(f"{results_path}model_comparison.csv") 
        print(f"  {name}: {scores.mean():.3f} ± {scores.std():.3f}  (chance={CHANCE_3CLASS:.3f})")

    return

def init_best_model(best_model):
    assert best_model in ['LR L2', 'LinearSVC', 'Simanova'], "Invalid model choice"
    model = None
    if best_model == 'LR L2':
        model = make_pipeline(
                    LogisticRegression(C=0.1, max_iter=1000,
                                        class_weight='balanced'))
    elif best_model == 'LinearSVC':
        model = make_pipeline(
                    LinearSVC(C=0.1, max_iter=2000,
                                class_weight='balanced'))
    elif best_model == 'Simanova':
        model = OvRSimanova(n_ch=n_ch, n_t=n_t, lam=1.0, kappa=100.0)
    return model

def decode_subject(best_model='Simanova'):
    model = init_best_model(best_model)


    subject_results = {}

    # pooled 
    all_train_X_p = simanova_preprocess(all_train_X)
    all_test_X_p  = simanova_preprocess(all_test_X)
    le = LabelEncoder()
    all_train_y_enc = le.fit_transform(all_train_y)
    all_test_y_enc  = le.transform(all_test_y)

    print("Fitting pooled model:", best_model)
    model.fit(all_train_X_p, all_train_y_enc)
    subject_results['pooled'] = (accuracy_score(all_train_y_enc, model.predict(all_train_X_p)),
                                accuracy_score(all_test_y_enc,  model.predict(all_test_X_p)))
    print(f"Pooled Train Accuracy: {subject_results['pooled'][0]:.4f}, Test Accuracy: {subject_results['pooled'][1]:.4f}")
    if best_model == 'Simanova':
        subject='pooled'
        imp_map = model.importance_map()
        np.save(f"{results_path}importance_map_subject_{subject}.npy", imp_map)
    
    
    # per subject
    for subject in subjects:
        model = init_best_model(best_model)
        train_X, train_y = data[subject]['training']
        test_X,  test_y  = data[subject]['test']
        train_X_p = simanova_preprocess(train_X)
        test_X_p  = simanova_preprocess(test_X)
        train_y_enc = le.transform(train_y)
        test_y_enc  = le.transform(test_y)

        model.fit(train_X_p, train_y_enc)
        subject_results[subject] = (accuracy_score(train_y_enc, model.predict(train_X_p)),
                                    accuracy_score(test_y_enc,  model.predict(test_X_p)))
        print(f"Subject {subject} Train Accuracy: {subject_results[subject][0]:.4f}, Test Accuracy: {subject_results[subject][1]:.4f}")
        
        if best_model == 'Simanova':
            imp_map = model.importance_map()
            np.save(f"{results_path}importance_map_subject_{subject}.npy", imp_map)

    df_subject = pd.DataFrame.from_dict(subject_results, orient='index',
                                columns=['train_acc', 'test_acc'])
    df_subject.to_csv(f"{results_path}subject_decoding_{best_model}.csv")
    return




def pairwise_category_decoding(best_model='Simanova'):
    model = SimanovaBayesianLR(n_ch=n_ch, n_t=n_t, lam=1.0, kappa=100.0)

    pairs = [('animal', 'tool'), ('animal', 'food'), ('tool', 'food')]
    pair_results = {}

    for c1, c2 in pairs:
        mask = np.isin(all_train_y, [c1, c2])
        Xp   = all_train_X[mask]
        yp   = (all_train_y[mask] == c2).astype(int)  # binary

        Xp = simanova_preprocess(Xp)
        le = LabelEncoder()
        yp_enc = le.fit_transform(yp)


        scores = cross_val_score(model, Xp, yp_enc, cv=StratifiedKFold(5, shuffle=True,
                random_state=42), scoring='accuracy', n_jobs=-1)
        
        pair_results[f'{c1} vs {c2}'] = (scores.mean(), scores.std())
        print(f"  {c1} vs {c2}: {scores.mean():.3f} ± {scores.std():.3f}  (chance=0.50)")

        pd.DataFrame.from_dict(pair_results, orient='index',
                            columns=['mean_acc', 'std_acc']
                            ).to_csv(f"{results_path}{best_model}_pairwise_decoding_accs.csv")



if __name__ == "__main__":
    # model_comparison()
    # decode_subject(best_model='Simanova')
    pairwise_category_decoding(best_model='Simanova')

