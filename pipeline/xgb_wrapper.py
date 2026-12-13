"""XGBoost classifier wrapper that accepts string class labels."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier as _BaseXGB
except Exception:  # pragma: no cover
    _BaseXGB = None


class XGBStringLabel(_BaseXGB if _BaseXGB is not None else object):
    def __init__(self, **kwargs):
        if _BaseXGB is None:
            raise RuntimeError("xgboost not installed")
        super().__init__(**kwargs)
        self._label_encoder = None

    def fit(self, X, y, **kwargs):
        le = LabelEncoder()
        y_enc = le.fit_transform(np.asarray(y).ravel())
        super().fit(X, y_enc, **kwargs)
        self._label_encoder = le
        return self

    @property
    def classes_(self):
        le = getattr(self, "_label_encoder", None)
        if le is not None:
            return le.classes_
        return super().classes_

    def predict(self, X, **kwargs):
        return self._label_encoder.inverse_transform(
            super().predict(X, **kwargs))
