r"""
Step 10 - Check the fusion evaluator against Ultralytics, and score the single-modality baselines
with exactly the same evaluator / ground truth / input size as the fusion models.

For each baseline (default: all four) on the val split:
  (a) "as Ultralytics val": frames padded 640x512 -> 640x544 (what YOLO val does), our matching + AP
      -> must agree with Ultralytics' own val (printed alongside); proves the evaluator is right
  (b) "as fusion": frames at 640x512 (no padding), same as 07/08 -> fair baseline for the fusion table
Ground truth = gt.txt, ignored rows removed, boxes clipped to the image (same as the YOLO labels).

Run:  C:\ra3env\Scripts\python.exe 10_check_evaluator.py               (all 4 baselines)
      C:\ra3env\Scripts\python.exe 10_check_evaluator.py d2_ir
      add --skip-ultra to skip Ultralytics' own val (faster)
Output: <WORK>\results\fusion\10_evaluator_check.csv
        <WORK>\results\fusion\10_baselines_same_evaluator.csv   (used by 08_eval_fusion.py)
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from config import ROOT, RUNS, YOLO_DIR, RESULTS, SUBSETS, name, label
from paired_data import read_boxes, frames, clip_boxes
from fusion_utils import match_tp, summarize, confusion_counts

PAD = 16                                         # 512 -> 544 (Ultralytics val rect shape for 640x512)


def det_acc(p, r):
    return 1 / (1 / p + 1 / r - 1) if p > 0 and r > 0 else 0.0


def score(model, vdir, dev, padded):
    tps, confs, n_gt, cm = [], [], 0, np.zeros(3, int)
    for seq in sorted(p for p in vdir.iterdir() if (p / "img1").exists()):
        gt = read_boxes(seq)
        for f, img_path in sorted(frames(seq).items()):
            img = cv2.imread(str(img_path))
            H, W = img.shape[:2]
            if padded:
                img = cv2.copyMakeBorder(img, PAD, PAD, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            r = model.predict(img, conf=0.001, iou=0.7, max_det=300, imgsz=img.shape[:2], device=dev,
                              verbose=False)[0]
            det, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            if padded:
                det[:, [1, 3]] = (det[:, [1, 3]] - PAD).clip(0, H)       # back to the original frame
            g = clip_boxes(gt.get(f, np.zeros((0, 4), np.float32)), W, H)
            tps.append(match_tp(det, g, conf=conf)); confs.append(conf); n_gt += len(g)
            cm += np.array(confusion_counts(det, conf, g, 0.25))
    m = summarize(np.concatenate(tps), np.concatenate(confs), n_gt)
    m.update(TP=int(cm[0]), FP=int(cm[1]), FN=int(cm[2]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=[name(d, m) for d, m in SUBSETS])
    ap.add_argument("--skip-ultra", action="store_true")
    a = ap.parse_args()
    dev = 0 if torch.cuda.is_available() else "cpu"
    check, base = [], []
    for n in a.runs:
        d, mod = n[1], n.split("_")[1]
        w = RUNS / n / "weights" / "best.pt"
        if not w.exists():
            print(f"[skip] {n}: {w} not found"); continue
        model = YOLO(str(w))
        vdir = ROOT / d / mod / "val"
        print(f"{n}: (a) padded like Ultralytics val ...")
        ma = score(model, vdir, dev, padded=True)
        print(f"{n}: (b) 640x512 like the fusion models ...")
        mb = score(model, vdir, dev, padded=False)
        u = None
        if not a.skip_ultra:
            print(f"{n}: Ultralytics val ...")
            u = model.val(data=str(YOLO_DIR / n / "data.yaml"), split="val", imgsz=640, batch=16, conf=0.001,
                          iou=0.7, device=dev, plots=False, verbose=False,
                          project=str(RESULTS / "fusion" / "_val"), name=n, exist_ok=True).box
        for k, key, uk in (("Precision", "P", "mp"), ("Recall", "R", "mr"), ("mAP50", "mAP50", "map50"),
                           ("mAP50-95", "mAP50_95", "map"), ("mAP75", "mAP75", "map75")):
            uv = 100 * float(getattr(u, uk)) if u is not None else np.nan
            check.append({"Run": n, "Metric": k, "Ultralytics val %": round(uv, 2),
                          "(a) ours, padded %": round(100 * ma[key], 2),
                          "diff (a)": round(100 * ma[key] - uv, 2),
                          "(b) ours, 640x512 %": round(100 * mb[key], 2)})
        base.append({"Subset": label(d, mod), "run": n,
                     "Precision %": round(100 * mb["P"], 2), "Recall %": round(100 * mb["R"], 2),
                     "F1 %": round(100 * mb["F1"], 2), "Det. accuracy %": round(100 * det_acc(mb["P"], mb["R"]), 2),
                     "mAP50 %": round(100 * mb["mAP50"], 2), "mAP50-95 %": round(100 * mb["mAP50_95"], 2),
                     "mAP75 %": round(100 * mb["mAP75"], 2),
                     "TP@0.25": mb["TP"], "FP@0.25": mb["FP"], "FN@0.25": mb["FN"]})
        print(f"  AP engine: {mb.get('engine', '?')}")
    out = RESULTS / "fusion"
    out.mkdir(parents=True, exist_ok=True)
    c, b = pd.DataFrame(check), pd.DataFrame(base)
    c.to_csv(out / "10_evaluator_check.csv", index=False)
    if len(b):
        old = out / "10_baselines_same_evaluator.csv"
        if old.exists():                                       # keep rows of runs not re-evaluated
            prev = pd.read_csv(old)
            b = pd.concat([prev[~prev.run.isin(b.run)], b], ignore_index=True)
        b.to_csv(old, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n========== EVALUATOR CHECK (val) ==========")
    print(c.to_string(index=False))
    if len(c) and c["diff (a)"].notna().any():
        worst = c[c.Metric.isin(["mAP50", "mAP50-95", "mAP75"])]["diff (a)"].abs().max()
        print(f"\nlargest mAP difference (a) vs Ultralytics: {worst:.2f} points -> "
              + ("OK, the evaluator matches Ultralytics." if worst <= 0.5 else
                 "still different - send this table."))
    print("\n========== BASELINES WITH THE FUSION EVALUATOR (640x512, val) ==========")
    print(b.drop(columns=["run"]).to_string(index=False))
    print("\n08_eval_fusion.py now uses these baseline numbers. Saved to", out)


if __name__ == "__main__":
    main()
