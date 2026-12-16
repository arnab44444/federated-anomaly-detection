"""Hyper-parameter appendix generated from the code (revision; reviewer request).

Reads the constructor defaults of every detector (inspect.signature), the experiment configurations of
experiments/run_hai.py (main suite, hybrid, BATADAL adaptation), the FLConfig defaults and the validation-selected
configurations (results/tuning/selected.json), so the appendix cannot drift from what was run.
Writes paper_journal/hyperparams.json.
"""
import dataclasses
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import run_hai as RH  # noqa: E402
from src.fl.trainer import FLConfig  # noqa: E402
from src.models import ts_models as TM  # noqa: E402
from src.eval.scoring import Calibrator  # noqa: E402

MODELS = {"mlp": TM.MLPForecaster, "gru": TM.GRUForecaster, "grufact": TM.GRUFactorised, "usad": TM.USAD,
          "gdn": TM.GDN, "stgnn": TM.STGNN, "hybrid": TM.HybridSTGNN}


def defaults(cls):
    return {k: v.default for k, v in inspect.signature(cls.__init__).parameters.items()
            if k not in ("self", "n_nodes", "window") and v.default is not inspect._empty}


def main():
    main_suite = RH.SUITES["main"]
    out = {"models": {}, "fl_defaults": {}, "suite": {}, "selected": {}, "batadal": {}, "calibrator": {}}
    for name, cls in MODELS.items():
        out["models"][name] = defaults(cls)
    out["fl_defaults"] = {f.name: f.default for f in dataclasses.fields(FLConfig)
                          if not isinstance(f.default, dataclasses._MISSING_TYPE)}
    out["fl_common"] = RH.COMMON_FL
    for k, m in {**main_suite, **RH.EXTRA_2305}.items():
        if isinstance(m, dict) and "model" in m and m["model"] in MODELS:
            out["suite"][k] = {"window": m.get("window"), "fl": m.get("fl"), "model_kw": m.get("model_kw")}
    sel = json.loads((ROOT / "results" / "tuning" / "selected.json").read_text())
    out["selected"] = {k: v["config"] for k, v in sel.items()}
    out["batadal"] = {"window": RH.BATADAL_WINDOW, "train_frac": 1.0, "local_epochs": 5}
    out["calibrator"] = defaults(Calibrator)
    (ROOT / "paper_journal" / "hyperparams.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
