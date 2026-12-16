"""Generate main.ipynb: a results viewer that reads everything from results/.

The notebook contains no hard-coded numbers; it regenerates the tables and
figures with experiments/analyze.py and displays them.
Usage: python experiments/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("# Topology leakage and the cost of private sensor graphs in federated ICS anomaly detection\n"
       "This notebook only **displays** results produced by the experiment scripts "
       "(`experiments/run_hai.py`, `experiments/run_edge.py`, `experiments/benchmark_efficiency.py`, `experiments/audit_toniot.py`, "
       "`experiments/analyze_hai2305.py`, `experiments/attack_topology.py`). "
       "No number in this notebook is typed by hand. Re-run the scripts to regenerate them.\n\n"
       "Pipeline: HAI 21.03 → 6 federated clients (contiguous operating periods) → federated pooled "
       "normalisation → spatio-temporal graph forecaster (TCN encoder + learned top-k sensor graph "
       "attention + residual forecasting) → FedPG training (node embeddings = learned graph stay private, "
       "the rest is aggregated) → per-site calibration on local validation data → detection on test1-5 "
       "and process-level root-cause localisation against HAI's attack_P1/P2/P3 labels."),
    code("import sys, subprocess\nfrom pathlib import Path\nfrom IPython.display import Markdown, Image, display\n"
         "ROOT = Path.cwd()\nsubprocess.run([sys.executable, 'experiments/analyze.py'], check=True, capture_output=True)\n"
         "subprocess.run([sys.executable, 'experiments/analyze_hai2305.py'], check=True, capture_output=True)\n"
         "def show(name):\n    p = ROOT / 'results' / 'tables' / f'{name}.md'\n"
         "    display(Markdown(p.read_text(encoding='utf-8')) if p.exists() else Markdown(f'*missing: {name}*'))\n"
         "def fig(name, width=750):\n    p = ROOT / 'results' / 'figures' / name\n"
         "    display(Image(filename=str(p), width=width)) if p.exists() else display(Markdown(f'*missing figure: {name}*'))"),
    md("## 1. Edge-IIoTset: serialisation leakage (independent confirmation of Galal, 2026)"),
    code("show('edge_serialisation_audit'); show('edge_leakage_effect')"),
    md("## 2. Edge-IIoTset: federated auto-encoder on corrected data (IID vs non-IID)"),
    code("show('edge_federated')"),
    md("## 3. HAI 21.03: main comparison"),
    code("show('hai_main'); show('hai_reference_metrics')"),
    md("### Statistical tests (ST-GNN + FedPG vs others)"),
    code("show('hai_significance_aucpr'); show('hai_significance_aucroc'); show('hai_significance_localisation')"),
    md("### Curves"),
    code("fig('convergence.png'); fig('train_val_curve.png', 500); fig('roc_pr.png'); fig('score_timeline_test2.png', 900); "
         "fig('confusion_proposed.png', 350)"),
    md("## 4. Root-cause localisation"),
    code("show('hai_localisation'); fig('graph_similarity_stgnn_fedpg.png', 400)"),
    md("## 5. Ablations"),
    code("show('hai_ablation')"),
    md("## 6. Byzantine robustness"),
    code("show('hai_robust_AUC-PR'); show('hai_robust_AUC-ROC'); show('hai_robust_ACat1'); fig('robustness_heatmap.png', 500)"),
    md("## 7. Communication efficiency"),
    code("show('hai_communication'); fig('communication_tradeoff.png', 500)"),
    md("## 8. Topology leakage (honest-but-curious server vs. HAI control loops)"),
    code("show('topology_leakage'); show('topology_leakage_components')"),
    md("### Stronger attackers on the same uploads (both datasets; `experiments/attack_topology.py`)"),
    code("show('topology_attacks')"),
    md("## 9. Data-scarce sites (1 h / 4 h of normal history per site)"),
    code("show('hai_data_scarce')"),
    md("## 10. Validation-tuned comparison incl. the hybrid ST-GNN-GRU model"),
    code("show('hai_tuned'); show('hai_tuned_significance'); show('tuning_search')"),
    md("## 11. Two Byzantine clients"),
    code("show('hai_robust_2attackers_AUC-PR'); show('hai_robust_2attackers_AUC-ROC'); fig('robustness_2attackers_heatmap.png', 500)"),
    md("## 12. Computational cost (RTX 3060)"),
    code("show('efficiency')"),
    md("## 13. Second ICS dataset: HAI 23.05 (8 clients, 52 attacks; nothing tuned on 23.05)"),
    code("show('hai2305_main'); show('topology_leakage_2305'); show('topology_leakage_2305_components'); "
         "show('topology_leakage_replication')"),
    md("### Replication of every claim on both datasets (default configurations)"),
    code("show('hai2305_replication')"),
    md("### Validation-tuned models on both datasets (incl. the tuned private GRU)"),
    code("show('tuned_both_datasets'); show('tuned_replication'); show('tuned_replication_operational')"),
    md("## 14. Third dataset, a different plant: BATADAL (C-Town water network)"),
    code("show('batadal_main'); show('topology_leakage_batadal'); show('topology_leakage_batadal_components'); "
         "show('topology_leakage_three_datasets')"),
    md("### Every claim on all three datasets"),
    code("show('replication_three_datasets'); show('tuned_three_datasets'); show('privacy_cost_vs_validation')"),
    md("### Detection vs leakage (paper figure)"),
    code("display(Image(filename=str(ROOT / 'paper' / 'figures' / 'fig_tradeoff.png'), width=950))"),
    md("## 15. ToN-IoT suitability audit (why it is not used; `experiments/audit_toniot.py`)"),
    code("show('toniot_audit')"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, ROOT / "main.ipynb")
print("wrote", ROOT / "main.ipynb")
