"""ToN-IoT (processed IoT telemetry) suitability audit - why it is not used.

The legacy proposal listed ToN-IoT as a third dataset. This script records,
reproducibly and on CPU only, the properties that make it unsuitable for a
federated multivariate sensor-graph anomaly-detection study:

  1. schema   - each device is a separate file with 1-3 telemetry features and
                no common feature space; devices barely share timestamps, so
                no multivariate sensor matrix (and no sensor graph) exists.
  2. labels   - attack share and attack types per device.
  3. duplicates - exact duplicate rows, duplicate (features, label) rows, and
                feature vectors that occur with both labels.
  4. time leakage - a classifier that sees ONLY the timestamp vs one that sees
                ONLY the telemetry values (random stratified 70/30 split, as in
                most published ToN-IoT results), 3 seeds.
  5. chronological view - how much normal-only history precedes the first
                attack (needed to train an unsupervised detector).

Usage: python experiments/audit_toniot.py --seeds 0 1 2
Writes results/toniot/audit.json and results/tables/toniot_audit.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")   # leave CPU headroom for other work

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "ton_iot" / "TON_IoT datasets" / "Processed_datasets" / "Processed_IoT_dataset"
OUT = ROOT / "results" / "toniot"
TABLE = ROOT / "results" / "tables" / "toniot_audit.md"
DEVICES = ["Fridge", "Garage_Door", "GPS_Tracker", "Modbus", "Motion_Light", "Thermostat", "Weather"]


def load(dev: str) -> pd.DataFrame:
    df = pd.read_csv(SRC / f"IoT_{dev}.csv", encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip()
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], format="%d-%b-%y %H:%M:%S", errors="coerce")
    df["label"] = df["label"].astype(int)
    return df


def encode(df: pd.DataFrame, cols) -> np.ndarray:
    out = []
    for c in cols:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().mean() > 0.99:
            out.append(num.fillna(num.median()).to_numpy(float))
        else:                                   # categorical (e.g. 'high'/'low', 'on'/'off', 'true'/'false')
            out.append(pd.factorize(df[c].str.lower())[0].astype(float))
    return np.column_stack(out)


def cv_auc(X, y, seeds):
    vals = []
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=s).fit(Xtr, ytr)
        vals.append(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    return float(np.mean(vals)), float(np.std(vals))


def audit_device(dev, seeds):
    df = load(dev)
    feats = [c for c in df.columns if c not in ("date", "time", "ts", "label", "type")]
    # some files contain blank rows (no date/time, often no values) that are all labelled 'normal';
    # count them and drop them, otherwise "missing timestamp" alone would identify normal rows
    bad_ts = int(df["ts"].isna().sum())
    bad_ts_labels = df.loc[df["ts"].isna(), "label"].value_counts().to_dict()
    df = df[df["ts"].notna()].reset_index(drop=True)
    y = df["label"].to_numpy()
    n = len(df)
    t = (df["ts"] - df["ts"].min()).dt.total_seconds().fillna(-1).to_numpy()
    tod = (df["ts"].dt.hour * 3600 + df["ts"].dt.minute * 60 + df["ts"].dt.second).fillna(-1).to_numpy()
    Xv = encode(df, feats)

    key_full = df[["date", "time"] + feats + ["label", "type"]]
    key_fl = df[feats + ["label"]]
    g = df.groupby(feats, sort=False)["label"].nunique()
    conflicting_rows = int(df.set_index(feats).index.isin(g[g > 1].index).sum())

    normal_ts = df.loc[df.label == 0, "ts"]
    first_attack = df.loc[df.label == 1, "ts"].min()
    pre = df[df["ts"] < first_attack]
    rec = {
        "device": dev, "features": feats, "n_features": len(feats), "rows": n,
        "blank_rows_dropped": bad_ts, "blank_rows_labels": bad_ts_labels,
        "time_span": [str(df["ts"].min()), str(df["ts"].max())],
        "attack_share": float(y.mean()),
        "attack_types": df.loc[df.label == 1, "type"].value_counts().to_dict(),
        "dup_full_row_share": float(key_full.duplicated().mean()),
        "dup_features_label_share": float(key_fl.duplicated().mean()),
        "conflicting_label_row_share": conflicting_rows / n,
        "distinct_feature_vectors": int(len(g)),
        "normal_rows_before_first_attack": int(len(pre)),
        "normal_hours_before_first_attack": float((first_attack - normal_ts.min()).total_seconds() / 3600),
        "_ts_set": set(df["ts"].dropna().astype("int64").tolist()),
    }
    rec["auc_timestamp_only"] = cv_auc(t[:, None], y, seeds)
    rec["auc_time_of_day_only"] = cv_auc(tod[:, None], y, seeds)
    rec["auc_values_only"] = cv_auc(Xv, y, seeds)
    rec["auc_values_plus_timestamp"] = cv_auc(np.c_[Xv, t], y, seeds)
    return rec


def fmt(m):
    return f"{m[0]:.3f} ± {m[1]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    recs = []
    for dev in DEVICES:
        r = audit_device(dev, args.seeds)
        print(dev, {k: v for k, v in r.items() if k.startswith("auc") or k.startswith("dup")}, flush=True)
        recs.append(r)

    # timestamp overlap: could the devices be aligned into one multivariate sensor matrix?
    sets = [r.pop("_ts_set") for r in recs]
    union = set().union(*sets)
    common_all = set.intersection(*sets)
    in_k = np.bincount([sum(ts in s for s in sets) for ts in union], minlength=len(sets) + 1)
    overlap = {"union_timestamps": len(union), "common_to_all_devices": len(common_all),
               "share_of_union_in_>=4_devices": float(in_k[4:].sum() / len(union))}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "audit.json", "w", encoding="utf-8") as f:
        json.dump({"seeds": args.seeds, "devices": recs, "timestamp_overlap": overlap}, f, indent=2, default=str)

    L = ["# ToN-IoT (processed IoT telemetry) audit",
         "",
         f"Random stratified 70/30 split, HistGradientBoosting, seeds {args.seeds} (mean ± std ROC-AUC).",
         "",
         "| Device | Features | Rows | Attack share | Dup. rows (features+label) | Conflicting-label rows "
         "| AUC timestamp only | AUC values only | AUC values + timestamp |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        L.append(f"| {r['device']} | {r['n_features']} | {r['rows']:,} | {r['attack_share']:.3f} | "
                 f"{r['dup_features_label_share']:.3f} | {r['conflicting_label_row_share']:.3f} | "
                 f"{fmt(r['auc_timestamp_only'])} | {fmt(r['auc_values_only'])} | {fmt(r['auc_values_plus_timestamp'])} |")
    L += ["",
          f"Timestamp overlap across the 7 devices: {overlap['union_timestamps']:,} distinct timestamps, "
          f"{overlap['common_to_all_devices']:,} common to all devices, "
          f"{overlap['share_of_union_in_>=4_devices']:.3%} present in at least 4 devices.",
          "Blank rows (no timestamp, all labelled normal) were dropped before the analysis: " + ", ".join(f"{r['device']} {r['blank_rows_dropped']:,}" for r in recs if r["blank_rows_dropped"]) + ".",
          "",
          "| Device | Time-of-day-only AUC | Normal hours before first attack | Exact duplicate rows | Attack types |",
          "|---|---|---|---|---|"]
    for r in recs:
        L.append(f"| {r['device']} | {fmt(r['auc_time_of_day_only'])} | {r['normal_hours_before_first_attack']:.1f} | "
                 f"{r['dup_full_row_share']:.3f} | {', '.join(f'{k} ({v:,})' for k, v in r['attack_types'].items())} |")
    TABLE.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
