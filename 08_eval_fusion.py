r"""
Step 8 - Evaluate the trained fusion detectors (best.pt in <WORK>\runs_fusion\*) on the val split and
compare with the single-modality YOLOv8-n baselines from 06_detection_report.py.

Metrics: P, R, F1 (max-F1 confidence), det. accuracy, mAP50, mAP50-95, mAP75, TP/FP/FN at conf 0.25,
parameters, inference ms per RGB-IR pair.

Run:  C:\ra3env\Scripts\python.exe 08_eval_fusion.py                  (all runs)
      C:\ra3env\Scripts\python.exe 08_eval_fusion.py d1_c2former_P3-P4  (selected runs)
Output: <WORK>\results\fusion\08_fusion_detection.csv / .md
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from config import WORK, RESULTS
from paired_data import PairedM3OT
from c2former_yolo import load_checkpoint
from fusion_utils import evaluate, detect_pair

OUT = RESULTS / "fusion"


def read_args(run_dir):
    d = {}
    f = run_dir / "args.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                d[k.strip()] = v.strip()
    return d


def pct(x):
    return round(100 * float(x), 2)


def det_acc(p, r):
    return 1 / (1 / p + 1 / r - 1) if p > 0 and r > 0 else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs_root = WORK / "runs_fusion"
    names = sys.argv[1:] or sorted(p.name for p in runs_root.iterdir() if (p / "best.pt").exists())
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = []
    for n in names:
        rd = runs_root / n
        if not (rd / "best.pt").exists():
            print(f"[skip] {n}: no best.pt"); continue
        args = read_args(rd)
        drone, lab, shift = args.get("drone", "1"), args.get("label_mod", "ir"), int(args.get("ir_shift", 0))
        model, ck = load_checkpoint(rd / "best.pt", dev)
        va = PairedM3OT(drone, "val", lab, augment=False, ir_shift=shift)
        print(f"evaluating {n} (drone {drone}, labels {lab}, best epoch {ck.get('best_epoch', '?')}) ...")
        m = evaluate(model, va, dev, batch=8)
        rgb, ir, _ = va._load(0)                                  # speed: 50 single-pair inferences
        for _ in range(5):
            detect_pair(model, rgb, ir, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            detect_pair(model, rgb, ir, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.time() - t0) / 50 * 1000
        rows.append({"Model": n, "Drone": f"Drone {drone}", "Evaluator": "fusion_utils",
                     "Input": "RGB+IR", "Labels": lab.upper(),
                     "Best epoch": ck.get("best_epoch", ""),
                     "Precision %": pct(m["P"]), "Recall %": pct(m["R"]), "F1 %": pct(m["F1"]),
                     "Det. accuracy %": pct(det_acc(m["P"], m["R"])),
                     "mAP50 %": pct(m["mAP50"]), "mAP50-95 %": pct(m["mAP50_95"]), "mAP75 %": pct(m["mAP75"]),
                     "TP@0.25": m["TP"], "FP@0.25": m["FP"], "FN@0.25": m["FN"],
                     "Params (M)": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                     "ms/pair (incl. NMS)": round(ms, 2)})

    # single-modality baselines (06_detection_report.py)
    same = RESULTS / "fusion" / "10_baselines_same_evaluator.csv"
    base_f = same if same.exists() else RESULTS / "detection_report" / "06_detection_scores.csv"
    tag = "same evaluator" if same.exists() else "Ultralytics val - run 10 for a fair comparison"
    print(f"baselines from: {base_f.name} ({tag})")
    if base_f.exists():
        b = pd.read_csv(base_f)
        for _, r in b.iterrows():
            d = r["Subset"].split()[1]
            rows.append({"Model": f"YOLOv8-n {r['Subset'].split()[-1]} only (baseline)", "Drone": f"Drone {d}",
                         "Evaluator": "fusion_utils" if same.exists() else "Ultralytics",
                         "Input": "RGB" if "RGB" in r["Subset"] else "IR",
                         "Labels": "RGB" if "RGB" in r["Subset"] else "IR",
                         "Precision %": r["Precision %"], "Recall %": r["Recall %"], "F1 %": r["F1 %"],
                         "Det. accuracy %": r["Det. accuracy %"], "mAP50 %": r["mAP50 %"],
                         "mAP50-95 %": r["mAP50-95 %"], "mAP75 %": r.get("mAP75 %", np.nan),
                         "TP@0.25": r.get("TP@0.25", np.nan), "FP@0.25": r.get("FP@0.25", np.nan),
                         "FN@0.25": r.get("FN@0.25", np.nan), "Params (M)": 3.01})
    df = pd.DataFrame(rows).sort_values(["Drone", "mAP50-95 %"], ascending=[True, False])
    df.to_csv(OUT / "08_fusion_detection.csv", index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
         ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (OUT / "08_fusion_detection.md").write_text("\n".join(md), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n================ FUSION vs SINGLE-MODALITY (val) ================")
    print(df.to_string(index=False))
    print("\nNote: fusion runs use IR labels by default -> compare primarily with the IR-only baseline.")
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
