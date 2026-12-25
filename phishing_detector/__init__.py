"""Phishing email classifier: TF-IDF n-grams plus structured email features."""

from .features import EmailFeatures, extract_features
from .model import PhishingClassifier, evaluate, load_dataset, train_test

__version__ = "0.1.0"
__all__ = ["EmailFeatures", "extract_features", "PhishingClassifier", "evaluate", "load_dataset", "train_test"]
