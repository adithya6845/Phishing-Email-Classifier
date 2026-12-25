# Phishing Email Classifier

A machine-learning classifier that labels an email as **phishing** or **legitimate** and explains *why*. It combines word and character n-gram TF-IDF features with hand-crafted signals such as link mismatches, raw-IP URLs, urgency language and requests for credentials or payment.

![Pipeline](docs/pipeline.png)

## Why not just TF-IDF on the text?

Phishers reuse wording that legitimate companies also use ("please verify", "your account"), so pure text models overfit to common words. The structured features capture behaviour instead: a link whose visible text says `sbi.co.in` but actually points to `secure-verify.zip`, a login page served from a raw IP address, or an email demanding action "within 24 hours". Character n-grams additionally catch obfuscated spellings like `veri-fy acc0unt`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/generate_synthetic_data.py       # demo dataset (1,200 emails)
python -m phishing_detector.cli train --data data/sample_emails.csv --model models/phishing.joblib --cv
python -m phishing_detector.cli predict --model models/phishing.joblib \
    --subject "URGENT: account suspended" \
    --body "Verify your password at http://88.1.2.3/login within 24 hours"
```

Output:

```
Verdict: PHISHING (phishing probability 99.95%)
Top contributing signals:
  num::urgency_hits                        +5.220
  num::ip_url_count                        +4.508
  num::credential_hits                     +2.416
  ...
```

You can also classify a raw `.eml` file with `predict --file message.eml`.

## Using it from Python

```python
from phishing_detector import PhishingClassifier
import pandas as pd

model = PhishingClassifier.load("models/phishing.joblib")
score = model.predict_proba(pd.DataFrame([{"subject": subj, "body": body}]))[0]
print("phishing" if score >= 0.5 else "legitimate", f"{score:.2%}")
```

## Features

| Group | Signals |
| --- | --- |
| Links | URL count, raw-IP URLs, suspicious TLDs (`.zip`, `.xyz`, `.top`, ...), link shorteners, anchor text that does not match its `href` |
| Language | Urgency words, credential/OTP requests, payment or prize bait |
| Formatting | Exclamation marks, uppercase ratio, HTML tags, attachment mentions, reply/forward markers |

## Project layout

```
phishing_detector/
  features.py   # structured feature extraction
  model.py      # training, evaluation, cross-validation, persistence
  cli.py        # train / predict commands
scripts/        # synthetic demo-data generator
tests/          # pytest suite (10 tests)
data/           # sample_emails.csv (synthetic)
```

## About the demo data

`data/sample_emails.csv` is **synthetic**, generated from templates by `scripts/generate_synthetic_data.py`. The perfect scores it produces are therefore *not* a real-world benchmark. For genuine results, train on a public corpus such as Enron (legitimate) combined with PhishTank or the Kaggle phishing email dataset:

```bash
python -m phishing_detector.cli train --data path/to/real_dataset.csv --model models/real.joblib --cv
```

The CSV needs `subject`, `body` and `label` columns (0 = legitimate, 1 = phishing).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Roadmap

- [ ] Evaluate on a real corpus and report precision/recall
- [ ] Detect showcase spam-overwriting and deceptive-stacking HTML tricks
- [ ] Optional sender-domain checks using SPF/DKIM results in headers
- [ ] Small FastAPI service for batch scoring
