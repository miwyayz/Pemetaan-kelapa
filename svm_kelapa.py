import numpy as np


class SVMTerkalibrasi:
    def _skala(self, X):
        X = np.where(X <= -9.99, self.med, X)
        return np.clip((X - self.med) / self.iqr, -5, 5)

    def predict_proba(self, X):
        return self.clf.predict_proba(self._skala(X))
