import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin


class SimanovaBayesianLR(BaseEstimator, ClassifierMixin):
    def __init__(self, n_ch, n_t, lam=1.0, kappa=100.0):
        self.n_ch  = n_ch
        self.n_t   = n_t
        self.lam   = lam
        self.kappa = kappa
        # ← REMOVED self.w_ = None here

    def _build_Q(self):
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
        Q        = self._build_Q()
        w0       = np.zeros(X.shape[1])
        res      = minimize(self._loss_grad, w0, args=(X, y, Q),
                            jac=True, method='L-BFGS-B',
                            options={'maxiter': 300, 'ftol': 1e-6})
        self.w_  = res.x   # ← fitted attribute set ONLY in fit()
        return self

    def predict_proba(self, X):
        return self._sigmoid(X @ self.w_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def importance_map(self):
        return np.abs(self.w_).reshape(self.n_ch, self.n_t)


class OvRSimanova(BaseEstimator, ClassifierMixin):
    def __init__(self, n_ch, n_t, lam=1.0, kappa=100.0):
        # ← REMOVED self.params = dict(...) — store individually
        self.n_ch  = n_ch
        self.n_t   = n_t
        self.lam   = lam
        self.kappa = kappa
        # ← REMOVED self.models_ and self.classes_ — fitted attrs only

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_  = {}
        for cls in self.classes_:
            m = SimanovaBayesianLR(          # ← use self.* not self.params
                n_ch=self.n_ch, n_t=self.n_t,
                lam=self.lam,   kappa=self.kappa
            )
            m.fit(X, (y == cls).astype(int))
            self.models_[cls] = m
        return self

    def predict(self, X):
        probs = np.stack([self.models_[c].predict_proba(X)
                          for c in self.classes_], axis=1)
        return self.classes_[np.argmax(probs, axis=1)]

    def importance_map(self):
        maps = np.stack([self.models_[c].importance_map()
                         for c in self.classes_])
        return maps.mean(axis=0)
