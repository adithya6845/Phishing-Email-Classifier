"""Command-line interface for training and using the phishing classifier.

Examples
--------
python -m phishing_detector.cli train --data data/sample_emails.csv --model models/phishing.joblib
python -m phishing_detector.cli predict --model models/phishing.joblib --file email.eml
python -m phishing_detector.cli predict --model models/phishing.joblib --subject "Urgent" --body "..."
"""

from __future__ import annotations

import argparse
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path

import pandas as pd

from .model import PhishingClassifier, cross_validate, load_dataset, train_test


def _read_eml(path: Path) -> tuple[str, str]:
    msg = BytesParser(policy=policy.default).parse(path.open("rb"))
    body = msg.get_body(preferencelist=("plain", "html"))
    text = body.get_content() if body else ""
    return str(msg["subject"] or ""), str(text)


def cmd_train(args: argparse.Namespace) -> int:
    df = load_dataset(args.data)
    print(f"Loaded {len(df)} emails ({int(df['label'].sum())} phishing, {int((df['label'] == 0).sum())} legitimate)")
    if args.cv:
        print("Cross-validation:", cross_validate(df, folds=args.folds))
    _, metrics = train_test(df, test_size=args.test_size, model_path=args.model)
    print(f"Test accuracy: {metrics['accuracy']}  F1(phishing): {metrics['f1_phishing']}  ROC-AUC: {metrics['roc_auc']}")
    print(f"Model saved to {args.model}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    model = PhishingClassifier.load(args.model)
    if args.file:
        subject, body = _read_eml(Path(args.file))
    else:
        subject, body = args.subject or "", args.body or ""
    if not (subject or body):
        print("Provide --file or --subject/--body", file=sys.stderr)
        return 2
    row = pd.DataFrame([{"subject": subject, "body": body}])
    score = float(model.predict_proba(row)[0])
    verdict = "PHISHING" if score >= args.threshold else "legitimate"
    print(f"Verdict: {verdict} (phishing probability {score:.2%})")
    print("Top contributing signals:")
    for name, value in model.explain(subject, body, top_k=args.top_k):
        print(f"  {name:40s} {value:+.3f}")
    return 0 if verdict == "legitimate" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phishing_detector", description="Phishing email classifier")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train a model from a labelled CSV")
    t.add_argument("--data", required=True)
    t.add_argument("--model", default="models/phishing.joblib")
    t.add_argument("--test-size", type=float, default=0.2)
    t.add_argument("--cv", action="store_true", help="also run k-fold cross-validation")
    t.add_argument("--folds", type=int, default=5)
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="classify one email")
    p.add_argument("--model", default="models/phishing.joblib")
    p.add_argument("--file", help="path to a .eml file")
    p.add_argument("--subject")
    p.add_argument("--body")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=10)
    p.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
