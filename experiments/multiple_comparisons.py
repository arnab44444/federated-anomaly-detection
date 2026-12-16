"""Holm correction for multiple comparisons (revision; reviewer request).

Two families are corrected separately (Holm 1979, controls the family-wise error rate at 0.05):

* "paper": every hypothesis test whose p-value the manuscript uses - the validation-tuned comparisons (Table VII and
  Section VI-F; paper_journal/data.json "tuned"), the default-setting comparisons cited in the text
  (data.json "default_comparisons") and the localisation Wilcoxon test (ST-GNN + FedPG vs GRU + FedPG, AC@1).
* "all": every paired test in the evidence tables (replication_three_datasets, tuned_three_datasets,
  tuned_replication_operational, hai_significance_localisation), duplicates removed - the most conservative view.

The event-level bootstrap p-values (bootstrap_events.json) are corrected as a third family when present.

Writes results/tables/holm.md|csv and results/bootstrap/holm.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import RESULTS_DIR  # noqa: E402

TAB = RESULTS_DIR / "tables"
LAB = {"cost_gru": "GRU: cost of privacy", "gain_gru": "GRU: gain from federation",
       "gru_private_vs_local": "GRU FedPG vs GRU local", "grupriv_vs_local": "GRU FedPG vs GRU local",
       "cost_stgnn": "ST-GNN: cost of privacy", "cost_hybrid": "Hybrid: cost of privacy", "cost_gdn": "GDN: cost of privacy",
       "stgnn_vs_grupriv": "ST-GNN FedPG vs GRU FedPG", "hybrid_vs_grupriv": "Hybrid FedPG vs GRU FedPG",
       "hybridlocal_vs_grupriv": "Hybrid local vs GRU FedPG", "best_vs_stgnnpriv": "Shared GRU vs private ST-GNN",
       "stgnnpg_vs_grulocal": "ST-GNN FedPG vs GRU local",
       "recall_stgnn_vs_grupriv": "ST-GNN FedPG vs GRU FedPG (event recall)",
       "rocauc_stgnn_vs_grupriv": "ST-GNN FedPG vs GRU FedPG (AUC-ROC)"}


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def paper_family():
    d = json.loads((ROOT / "paper_journal" / "data.json").read_text(encoding="utf-8"))
    rows = []
    for setting, key in (("tuned", "tuned"), ("default", "default_comparisons")):
        for ds, block in d[key].items():
            comps = block["comparisons"] if setting == "tuned" else block
            for k, c in comps.items():
                if c is None or c.get("p") is None:
                    continue
                metric = "event recall" if k.startswith("recall") else "AUC-ROC" if k.startswith("rocauc") else "AUC-PR"
                rows.append({"family": "paper", "setting": setting, "dataset": ds, "key": k,
                             "comparison": LAB.get(k, k), "metric": metric, "delta": c["d"], "p": c["p"]})
    loc = pd.read_csv(TAB / "hai_significance_localisation.csv")
    r = loc[loc.iloc[:, 0].astype(str).str.contains("GRU \\+ FedPG \\(private input", regex=True)]
    if len(r):
        r = r.iloc[0]
        rows.append({"family": "paper", "setting": "default", "dataset": "HAI 21.03", "key": "loc_stgnn_vs_grupriv",
                     "comparison": "ST-GNN FedPG vs GRU FedPG (AC@1, Wilcoxon)", "metric": "AC@1",
                     "delta": float(r.iloc[1]) - float(r.iloc[2]), "p": float(r.iloc[3])})
    return rows


PAT = re.compile(r"\(Δ\s*([+\-−]?[\d.]+),\s*p=([\deE.\-+]+)\)")


def all_family():
    rows, seen = [], set()
    for name in ("replication_three_datasets", "tuned_three_datasets", "tuned_replication_operational"):
        df = pd.read_csv(TAB / f"{name}.csv")
        for _, r in df.iterrows():
            lab = " / ".join(str(x) for x in r.iloc[:2] if not str(x).startswith(("HAI", "BATADAL")) and "vs " in str(x) or ":" in str(x))
            for col in df.columns:
                m = PAT.search(str(r[col]))
                if not m:
                    continue
                key = (str(r[col]).split("(")[0].strip(), m.group(2))
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"family": "all", "table": name, "dataset": col, "comparison": str(r.iloc[0]) + " | " + str(r.iloc[1]),
                             "p": float(m.group(2))})
    loc = pd.read_csv(TAB / "hai_significance_localisation.csv")
    for _, r in loc.iterrows():
        rows.append({"family": "all", "table": "hai_significance_localisation", "dataset": "HAI 21.03",
                     "comparison": "AC@1 ST-GNN FedPG vs " + str(r.iloc[0]), "p": float(r.iloc[3])})
    return rows


def main():
    P = paper_family()
    for r, a in zip(P, holm([r["p"] for r in P])):
        r["p_holm"] = float(a)
    A = all_family()
    for r, a in zip(A, holm([r["p"] for r in A])):
        r["p_holm"] = float(a)
    bfile = RESULTS_DIR / "bootstrap" / "bootstrap_events.json"
    Bt = []
    if bfile.exists():
        Bt = [r for r in json.loads(bfile.read_text()) if r["kind"] == "comparison"]
        for r, a in zip(Bt, holm([r["p_boot"] for r in Bt])):
            r["p_boot_holm"] = float(a)
    out = {"paper": P, "all": A, "bootstrap": Bt,
           "summary": {"paper": {"m": len(P), "raw_sig": int(sum(r["p"] < 0.05 for r in P)),
                                 "holm_sig": int(sum(r["p_holm"] < 0.05 for r in P))},
                       "all": {"m": len(A), "raw_sig": int(sum(r["p"] < 0.05 for r in A)),
                               "holm_sig": int(sum(r["p_holm"] < 0.05 for r in A))},
                       "bootstrap": {"m": len(Bt), "raw_sig": int(sum(r["p_boot"] < 0.05 for r in Bt)),
                                     "holm_sig": int(sum(r["p_boot_holm"] < 0.05 for r in Bt))}}}
    (RESULTS_DIR / "bootstrap").mkdir(exist_ok=True)
    (RESULTS_DIR / "bootstrap" / "holm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    t = pd.DataFrame([{"Setting": r["setting"], "Dataset": r["dataset"], "Comparison": r["comparison"], "Metric": r["metric"],
                       "Δ": f"{r['delta']:+.3f}", "p (raw)": f"{r['p']:.4f}", "p (Holm, paper family)": f"{r['p_holm']:.4f}",
                       "significant raw / Holm": f"{'yes' if r['p'] < 0.05 else 'no'} / {'yes' if r['p_holm'] < 0.05 else 'no'}"}
                      for r in sorted(P, key=lambda r: r["p"])])
    t.to_csv(TAB / "holm.csv", index=False)
    s = out["summary"]
    note = (f"Holm-corrected p-values. Paper family (every test the manuscript uses): m = {s['paper']['m']}, "
            f"{s['paper']['raw_sig']} significant at 0.05 before and {s['paper']['holm_sig']} after correction. "
            f"All tests in the evidence tables: m = {s['all']['m']}, {s['all']['raw_sig']} before / {s['all']['holm_sig']} after. "
            + (f"Event-level bootstrap comparisons: m = {s['bootstrap']['m']}, {s['bootstrap']['raw_sig']} before / "
               f"{s['bootstrap']['holm_sig']} after." if Bt else "") + "\n\n")
    (TAB / "holm.md").write_text(note + t.to_markdown(index=False), encoding="utf-8")
    print(note)
    print(t.to_string())


if __name__ == "__main__":
    main()
