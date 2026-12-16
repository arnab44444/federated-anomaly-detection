"""Analysis of the Kaggle GPU experiments of the second revision (run_revision_gpu.py, run_tuning.py MLP/GRU-PG).

Residual experiment (decision rule stated before the runs, 13 Dec 2026): the hypothesis "a residual forecast
prevents the per-site threshold failures" is supported on a dataset if (a) every GRU variant with residual has fewer
failing sites than the same configuration without it wherever the latter fails, and (b) removing the residual from
GRU-PG produces failing sites. Failing site: point-wise FPR > 0.2 on normal test rows at the site's validation threshold.
Each comparison uses runs from the same hardware (Kaggle T4 GPU for HAI, Kaggle CPU for BATADAL).

Fairness: tuned MLP / GRU-PG (run_tuning.py, validation-only search on HAI 21.03 seed 0) vs. their default
configuration, and USAD with the original protocol (last round) vs. validation-selected round.
Paired t-test over the 3 seeds (descriptive; these tests are not part of the Holm family of the main analysis).
Writes results/tables/revision_residual.md|csv, revision_fairness.md|csv and results/bootstrap/revision_gpu.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import RESULTS_DIR  # noqa: E402

DIR = {"21.03": "hai", "23.05": "hai2305", "batadal": "batadal"}
DSN = {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}
SEEDS = (0, 1, 2)


def load(version, sub, name):
    out = {}
    for s in SEEDS:
        f = RESULTS_DIR / DIR[version] / sub / f"{name}__seed{s}.json"
        if f.exists():
            r = json.loads(f.read_text())
            pc = r["eval"]["per_client"]
            fpr = [c["main"]["confusion"]["fp"] / max(1, c["main"]["confusion"]["fp"] + c["main"]["confusion"]["tn"]) for c in pc]
            out[s] = {"auc_pr": r["eval"]["summary"]["main.auc_pr"]["mean"], "fails": int(sum(x > 0.2 for x in fpr)),
                      "sites": len(fpr), "best_round": r.get("best_round"), "device": r.get("device", "")}
    return out


def compare(version, a, b, label_a, label_b, what):
    """a = variant, b = reference; both dicts seed -> metrics."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    xa, xb = np.array([a[s]["auc_pr"] for s in seeds]), np.array([b[s]["auc_pr"] for s in seeds])
    p = float(ttest_rel(xa, xb).pvalue) if len(seeds) >= 2 and np.std(xa - xb) > 0 else float("nan")
    fa, fb = sum(a[s]["fails"] for s in seeds), sum(b[s]["fails"] for s in seeds)
    n = sum(a[s]["sites"] for s in seeds)
    return {"dataset": DSN[version], "comparison": what, "variant": label_a, "reference": label_b, "seeds": len(seeds),
            "auc_pr_variant": float(xa.mean()), "auc_pr_variant_std": float(xa.std()),
            "auc_pr_reference": float(xb.mean()), "auc_pr_reference_std": float(xb.std()),
            "delta": float((xa - xb).mean()), "p": p, "fails_variant": fa, "fails_reference": fb, "sites": n,
            "best_round_variant": [a[s]["best_round"] for s in seeds], "best_round_reference": [b[s]["best_round"] for s in seeds]}


def main():
    res, fair = [], []
    for v in DIR:
        for fam, lab in (("gru_fedavg", "GRU + FedAvg"), ("gru_fedpg_full", "GRU + FedPG"), ("gru_local", "GRU local-only")):
            r = compare(v, load(v, "revision", f"{fam}_res"), load(v, "revision", f"{fam}_ref"),
                        f"{lab}, residual", f"{lab}, no residual", "add residual (tuned GRU)")
            if r:
                res.append(r)
        for fam, lab in (("grufact_fedpg", "GRU-PG + FedPG"), ("grufact_local", "GRU-PG local-only")):
            r = compare(v, load(v, "revision", f"{fam}_nores"), load(v, "revision", f"{fam}_ref"),
                        f"{lab}, no residual", f"{lab}, residual", "remove residual (default GRU-PG)")
            if r:
                res.append(r)
        # fairness: tuned vs default (same hardware), USAD protocol
        r = compare(v, load(v, "tuned", "mlp_fedavg"), load(v, "revision", "mlp_fedavg_ref"), "MLP + FedAvg, tuned", "MLP + FedAvg, default", "tuning")
        if r:
            fair.append(r)
        r = compare(v, load(v, "tuned", "grufact_fedavg"), load(v, "revision", "grufact_fedavg_ref"), "GRU-PG + FedAvg, tuned", "GRU-PG + FedAvg, default", "tuning")
        if r:
            fair.append(r)
        for fam, lab in (("grufact_fedpg", "GRU-PG + FedPG"), ("grufact_local", "GRU-PG local-only")):
            r = compare(v, load(v, "tuned", fam), load(v, "revision", f"{fam}_ref"), f"{lab}, tuned", f"{lab}, default", "tuning")
            if r:
                fair.append(r)
        r = compare(v, load(v, "revision", "usad_fedavg_last"), load(v, "revision", "usad_fedavg_ref"),
                    "USAD + FedAvg, last round", "USAD + FedAvg, validation-selected round", "USAD protocol")
        if r:
            fair.append(r)
    # tuned GRU-PG FedPG vs tuned private GRU (the comparison the reviewer asked about), same hardware not available
    # for the GRU (local runs) -> reported descriptively in the text only
    sel = json.loads((RESULTS_DIR / "tuning" / "selected.json").read_text())
    tuned_cfg = {k: sel[k]["config"] for k in ("mlp_fedavg", "grufact_fedpg") if k in sel}
    (RESULTS_DIR / "bootstrap").mkdir(exist_ok=True)
    (RESULTS_DIR / "bootstrap" / "revision_gpu.json").write_text(json.dumps({"residual": res, "fairness": fair,
                                                                              "selected": tuned_cfg}, indent=1), encoding="utf-8")

    def fmt(rows, note, name):
        t = pd.DataFrame([{"Dataset": r["dataset"], "Variant": r["variant"], "Reference": r["reference"],
                           "AUC-PR variant": f"{r['auc_pr_variant']:.3f} ± {r['auc_pr_variant_std']:.3f}",
                           "AUC-PR reference": f"{r['auc_pr_reference']:.3f} ± {r['auc_pr_reference_std']:.3f}",
                           "Δ": f"{r['delta']:+.3f}", "p": ("–" if not np.isfinite(r["p"]) else ("<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}")),
                           "failing sites variant / reference": f"{r['fails_variant']} / {r['fails_reference']} of {r['sites']}",
                           "seeds": r["seeds"]} for r in rows])
        t.to_csv(RESULTS_DIR / "tables" / f"{name}.csv", index=False)
        (RESULTS_DIR / "tables" / f"{name}.md").write_text(note + "\n\n" + t.to_markdown(index=False), encoding="utf-8")
        print(t.to_string())

    fmt(res, "Residual-forecast experiment (pre-specified): same configuration with and without residual forecast, same "
             "hardware (Kaggle T4 GPU for HAI, Kaggle CPU for BATADAL). Failing site: point-wise FPR > 0.2 at the validation "
             "threshold (site = seed x client). Paired t-test over 3 seeds (descriptive).", "revision_residual")
    fmt(fair, "Baseline fairness: MLP and GRU-PG after the same validation-only search as the other families (HAI 21.03, "
              f"seed 0; selected: {tuned_cfg}), and USAD with the original protocol (last round). References: default "
              "configurations re-run on the same hardware. Paired t-test over 3 seeds (descriptive).", "revision_fairness")


if __name__ == "__main__":
    main()
