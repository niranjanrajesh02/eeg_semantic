import numpy as np



def simanova_preprocess(X, t_mask=None):
    """X: (trials, channels, times) → (trials, channels*times) standardized."""
    assert X.ndim == 3, "Expected X to be (trials, channels, times)"
    if t_mask is not None:
        X_win  = X[:, :, t_mask]                     
    else:
        X_win  = X
    X_flat = X_win.reshape(len(X_win), -1).astype(float)
    # Standardize across all features per trial 
    mu  = X_flat.mean(axis=1, keepdims=True)
    std = X_flat.std(axis=1,  keepdims=True) + 1e-8
    return (X_flat - mu) / std