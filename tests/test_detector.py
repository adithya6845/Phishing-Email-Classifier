import pandas as pd
import pytest

from phishing_detector.features import NUMERIC_FEATURES, extract_features, features_frame
from phishing_detector.model import PhishingClassifier, cross_validate, evaluate, load_dataset, validate_frame


@pytest.fixture(scope="module")
def dataset():
    return load_dataset("data/sample_emails.csv")


@pytest.fixture(scope="module")
def trained(dataset):
    return PhishingClassifier().fit(dataset)


def test_url_and_urgency_features():
    f = extract_features("URGENT verify now", "Click http://10.0.0.1/login and https://bit.ly/x")
    assert f.url_count == 2
    assert f.ip_url_count == 1
    assert f.shortener_count == 1
    assert f.urgency_hits >= 2
    assert f.uppercase_ratio > 0.15
    assert extract_features("ACCOUNT SUSPENDED NOW", "VERIFY").uppercase_ratio == 1.0


def test_mismatched_link_detected():
    body = '<a href="https://evil.zip/login">https://sbi.co.in/login</a>'
    assert extract_features("Update", body).has_mismatched_link == 1


def test_suspicious_tld():
    assert extract_features("x", "go to https://secure-verify.zip/a").suspicious_tld_count == 1


def test_features_frame_columns(dataset):
    frame = features_frame(dataset.head(5))
    assert list(frame.columns) == NUMERIC_FEATURES


def test_validate_frame_rejects_bad_labels():
    with pytest.raises(ValueError):
        validate_frame(pd.DataFrame({"subject": ["a"], "body": ["b"], "label": [2]}))


def test_validate_frame_rejects_missing_columns():
    with pytest.raises(ValueError):
        validate_frame(pd.DataFrame({"subject": ["a"]}))


def test_model_separates_obvious_cases(trained):
    df = pd.DataFrame([
        {"subject": "Hi, lunch tomorrow?", "body": "Want to grab lunch at 1pm near the office?"},
        {"subject": "URGENT account suspended", "body": "Verify your password and OTP at http://45.12.3.9/login within 24 hours!!"},
    ])
    proba = trained.predict_proba(df)
    assert proba[0] < 0.5 < proba[1]


def test_cross_validation_accuracy(dataset):
    result = cross_validate(dataset, folds=3)
    assert result["accuracy"] > 0.85
    assert result["roc_auc"] > 0.9


def test_save_and_load_roundtrip(trained, tmp_path, dataset):
    path = tmp_path / "model.joblib"
    trained.save(path)
    loaded = PhishingClassifier.load(path)
    assert evaluate(loaded, dataset.head(20))["accuracy"] == evaluate(trained, dataset.head(20))["accuracy"]


def test_explain_returns_ranked_features(trained):
    signals = trained.explain("URGENT verify", "verify your password at http://1.2.3.4/login now")
    assert len(signals) == 10
    assert abs(signals[0][1]) >= abs(signals[-1][1])
