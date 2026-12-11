"""Fit the metadata model on real YouTube numbers and write model.json.

    python train.py --data videos_dataset.csv --out model.json

Label: a video counts as "high engagement" when its (likes + comments) / views
beats the median of videos of the same format (Short vs long) in the sample.
Splitting by format matters because Shorts and long videos have different
engagement baselines, and mixing them would teach the model that duration is
the whole story.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import statistics as stats
import sys

from dopamine_predictor import (
    METADATA_FEATURES,
    Standardizer,
    auc,
    fit_logistic,
    kfold_indices,
    metadata_features,
    predict_proba,
    save_model,
)

MIN_VIEWS = 500
MIN_AGE_DAYS = 30
MAX_AGE_DAYS = 730


def load_rows(path, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("likes"):
                continue
            views = int(r["views"] or 0)
            if views < MIN_VIEWS:
                continue
            try:
                pub = dt.datetime.fromisoformat(r["published_at"].replace("Z", "+00:00"))
            except ValueError:
                continue
            age = (now - pub).days
            if not (MIN_AGE_DAYS <= age <= MAX_AGE_DAYS):
                continue
            likes = int(r["likes"])
            comments = int(r["comments"] or 0)
            duration = int(r["duration_sec"] or 0)
            if duration <= 0:
                continue
            tags = [t for t in (r.get("tags") or "").split("|") if t]
            out.append(
                {
                    "video_id": r["video_id"],
                    "title": r["title"],
                    "description": r["description"],
                    "duration_sec": duration,
                    "views": views,
                    "engagement_rate": (likes + comments) / views,
                    "is_short": duration <= 65,
                    "features": metadata_features(r["title"], r["description"], len(tags), duration),
                }
            )
    return out


def label_rows(rows):
    for bucket in (True, False):
        group = [r for r in rows if r["is_short"] == bucket]
        if not group:
            continue
        med = stats.median(r["engagement_rate"] for r in group)
        for r in group:
            r["label"] = 1 if r["engagement_rate"] > med else 0
            r["bucket_median"] = med
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="videos_dataset.csv")
    ap.add_argument("--out", default="model.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--l2", type=float, default=1e-3)
    args = ap.parse_args()

    rows = label_rows(load_rows(args.data))
    if len(rows) < 80:
        sys.exit(f"only {len(rows)} usable rows; collect more data first")
    X_raw = [r["features"] for r in rows]
    y = [r["label"] for r in rows]

    # Cross-validated AUC, so the README can state how much signal is real.
    folds = kfold_indices(len(rows), args.folds)
    fold_aucs = []
    for k in range(args.folds):
        test_idx = set(folds[k])
        train_rows = [X_raw[i] for i in range(len(rows)) if i not in test_idx]
        train_y = [y[i] for i in range(len(rows)) if i not in test_idx]
        test_rows = [X_raw[i] for i in sorted(test_idx)]
        test_y = [y[i] for i in sorted(test_idx)]
        sc = Standardizer.fit(METADATA_FEATURES, train_rows)
        w, b = fit_logistic(sc.transform(train_rows), train_y, l2=args.l2)
        preds = [predict_proba(w, b, x) for x in sc.transform(test_rows)]
        fold_aucs.append(auc(preds, test_y))

    scaler = Standardizer.fit(METADATA_FEATURES, X_raw)
    weights, bias = fit_logistic(scaler.transform(X_raw), y, l2=args.l2)
    in_sample = [predict_proba(weights, bias, x) for x in scaler.transform(X_raw)]

    medians = {}
    for bucket in (True, False):
        vals = [r["bucket_median"] for r in rows if r["is_short"] == bucket]
        if vals:
            medians["short" if bucket else "long"] = round(vals[0], 5)

    with open(args.data, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:12]

    model = {
        "version": 1,
        "kind": "logistic-regression",
        "label": "engagement_rate = (likes + comments) / views, median-split within format",
        "features": METADATA_FEATURES,
        "means": scaler.means,
        "stds": scaler.stds,
        "weights": weights,
        "bias": bias,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "n_rows": len(rows),
        "n_videos_collected": sum(1 for _ in csv.DictReader(open(args.data, encoding="utf-8"))),
        "base_rate": round(sum(y) / len(y), 4),
        "cv_auc_mean": round(sum(fold_aucs) / len(fold_aucs), 4),
        "cv_auc_folds": [round(a, 4) for a in fold_aucs],
        "in_sample_auc": round(auc(in_sample, y), 4),
        "bucket_median_engagement": medians,
        "data_file": os.path.basename(args.data),
        "data_sha256_12": digest,
        "filters": {
            "min_views": MIN_VIEWS,
            "min_age_days": MIN_AGE_DAYS,
            "max_age_days": MAX_AGE_DAYS,
        },
    }
    save_model(args.out, model)

    ranked = sorted(zip(METADATA_FEATURES, weights), key=lambda t: -abs(t[1]))
    print(f"rows: {len(rows)}  base rate: {model['base_rate']}")
    print(f"CV AUC: {model['cv_auc_mean']}  folds: {model['cv_auc_folds']}")
    print("largest weights (standardised):")
    for name, w in ranked:
        print(f"  {name:20s} {w:+.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
