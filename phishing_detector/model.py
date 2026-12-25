"""Training, evaluation and inference for the phishing email classifier.

The model combines word and character n-gram TF-IDF features with the numeric
features from :mod:`phishing_detector.features` in a single scikit-learn
pipeline. Character n-grams help catch obfuscated spelling such as
"veri-fy acc0unt".
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import NUMERIC_FEATURES, combined_text, extract_features, features_frame

REQUIRED_COLUMNS = {"subject", "body", "label"}


class PhishingClassifier:
    """Logistic-regression classifier over text n-grams plus structured features."""

    def __init__(self, C: float = 4.0, max_features: int = 20_000, seed: int = 42):
        self.C = C
        self.max_features = max_features
        self.seed = seed
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), max_features=max_features, min_df=1, sublinear_tf=True
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=max_features, sublinear_tf=True
        )
        self.scaler = StandardScaler(with_mean=False)
        self.clf = LogisticRegression(
            C=C, max_iter=2_000, class_weight="balanced", solver="liblinear", random_state=seed
        )
        self.feature_names: list[str] = []

    # ------------------------------------------------------------------ helpers
    def _matrix(self, df: pd.DataFrame, fit: bool):
        text = combined_text(df)
        numeric = features_frame(df).astype(float).values
        if fit:
            word = self.word_vec.fit_transform(text)
            char = self.char_vec.fit_transform(text)
            num = self.scaler.fit_transform(numeric)
        else:
            word = self.word_vec.transform(text)
            char = self.char_vec.transform(text)
            num = self.scaler.transform(numeric)
        return hstack([word, char, csr_matrix(num)]).tocsr()

    def _labels(self, df: pd.DataFrame) -> np.ndarray:
        return df["label"].astype(int).values

    # --------------------------------------------------------------------- api
    def fit(self, df: pd.DataFrame) -> "PhishingClassifier":
        validate_frame(df)
        X = self._matrix(df, fit=True)
        self.clf.fit(X, self._labels(df))
        self.feature_names = (
            [f"word::{t}" for t in self.word_vec.get_feature_names_out()]
            + [f"char::{t}" for t in self.char_vec.get_feature_names_out()]
            + [f"num::{n}" for n in NUMERIC_FEATURES]
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict(self._matrix(df, fit=False))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability that each email is phishing."""
        return self.clf.predict_proba(self._matrix(df, fit=False))[:, 1]

    def explain(self, subject: str, body: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the features pushing this email toward phishing (positive) or ham (negative)."""
        row = pd.DataFrame([{"subject": subject, "body": body}])
        X = self._matrix(row, fit=False)
        contributions = X.toarray()[0] * self.clf.coef_[0]
        order = np.argsort(-np.abs(contributions))[:top_k]
        return [(self.feature_names[i], float(contributions[i])) for i in order]

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "PhishingClassifier":
        return joblib.load(path)


def validate_frame(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"dataset is missing columns: {', '.join(sorted(missing))}")
    if not set(df["label"].astype(int).unique()) <= {0, 1}:
        raise ValueError("label column must contain only 0 (ham) and 1 (phishing)")


def evaluate(model: PhishingClassifier, df: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Compute classification metrics for a labelled frame."""
    y = df["label"].astype(int).values
    proba = model.predict_proba(df)
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "f1_phishing": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4) if len(set(y)) > 1 else None,
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "report": classification_report(y, pred, target_names=["ham", "phishing"], zero_division=0),
    }


def cross_validate(df: pd.DataFrame, folds: int = 5) -> dict:
    """Out-of-fold predictions with a fresh model, so metrics reflect unseen data."""
    validate_frame(df)
    model = PhishingClassifier()
    X = model._matrix(df, fit=True)
    y = model._labels(df)
    oof = cross_val_predict(model.clf, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    pred = (oof >= 0.5).astype(int)
    return {
        "folds": folds,
        "accuracy": round(accuracy_score(y, pred), 4),
        "f1_phishing": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, oof), 4),
    }


def train_test(df: pd.DataFrame, test_size: float = 0.2, model_path: str | Path | None = None) -> tuple[PhishingClassifier, dict]:
    validate_frame(df)
    train, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=42)
    model = PhishingClassifier().fit(train)
    metrics = evaluate(model, test)
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)
        Path(model_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, metrics


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV with subject, body and label (0 = legitimate, 1 = phishing)."""
    df = pd.read_csv(path).fillna("")
    validate_frame(df)
    return df


__all__ = [
    "PhishingClassifier",
    "cross_validate",
    "evaluate",
    "load_dataset",
    "train_test",
    "Pipeline",
    "extract_features",
]
