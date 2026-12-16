r"""
Step 11 - Find why fusion_utils and Ultralytics val disagree (diagnostic, one baseline, ~3 min).

Predicts once on the val frames exactly as Ultralytics val does (padded to 640x544), then scores the
SAME detections in several ways. The variant that reproduces Ultralytics' number shows the cause.

Run:  C:\ra3env\Scripts\python.exe 11_eval_diagnose.py d1_rgb
"""
import logging
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from config import ROOT, RUNS, YOLO_DIR, RESULTS
from paired_data import read_boxes, frames, clip_boxes
from fusion_utils import box_iou, match_tp, summarize, IOUV

PAD = 16
LOGGER.setLevel(logging.ERROR)


def match_ultra(pred, gt):
    """Ultralytics DetectionValidator.match_predictions, copied (no re-sort before the 2nd unique)."""
    tp = np.zeros((len(pred), 10), bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    iou = box_iou(gt, pred)
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1].astype(int), i] = True
    return tp


def label_txt(img_path, W, H):
    """GT exactly as Ultralytics reads it (the YOLO .txt written by 01, next to the image)."""
    f = img_path.with_suffix(".txt")
    if not f.exists() or f.stat().st_size == 0:
        return np.zeros((0, 4), np.float32)
    a = np.loadtxt(f, ndmin=2)[:, 1:5]
    x, y, w, h = a.T
    return np.stack([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], 1).astype(np.float32)


def numpy_summary(tp, conf, n):
    import fusion_utils as fu
    import builtins
    real = builtins.__import__

    def block(name, *a, **k):                      # force the numpy fallback
        if name.startswith("ultralytics.utils.metrics"):
            raise ImportError
        return real(name, *a, **k)
    builtins.__import__ = block
    try:
        return fu.summarize(tp, conf, n)
    finally:
        builtins.__import__ = real


def main():
    n = sys.argv[1] if len(sys.argv) > 1 else "d1_rgb"
    d, mod = n[1], n.split("_")[1]
    dev = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(RUNS / n / "weights" / "best.pt"))
    preds, gts_txt, gts_lbl, keys = [], {}, {}, []
    for seq in sorted(p for p in (ROOT / d / mod / "val").iterdir() if (p / "img1").exists()):
        gt = read_boxes(seq)
        fr = frames(seq)
        for f, ip in sorted(fr.items()):
            img = cv2.imread(str(ip)); H, W = img.shape[:2]
            for half in (False, True):
                x = cv2.copyMakeBorder(img, PAD, PAD, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
                r = model.predict(x, conf=0.001, iou=0.7, max_det=300, imgsz=x.shape[:2], device=dev,
                                  half=half and dev != "cpu", verbose=False)[0]
                b = r.boxes.xyxy.cpu().numpy(); b[:, [1, 3]] = (b[:, [1, 3]] - PAD).clip(0, H)
                preds.append(((seq.name, f), half, b, r.boxes.conf.cpu().numpy()))
            gts_txt[(seq.name, f)] = (gt, W, H)
            gts_lbl[(seq.name, f)] = label_txt(ip, W, H)
            keys.append((seq.name, f))
    print(f"{n}: {len(keys)} frames predicted (fp32 + fp16)")

    def run(half=False, gt_mode="gt_clip", matcher=match_tp, engine="ultra", shift=0):
        tps, confs, ng = [], [], 0
        for k, h, b, c in preds:
            if h != half:
                continue
            key = (k[0], k[1] + shift)
            empty = np.zeros((0, 4), np.float32)
            if gt_mode == "label":
                g = gts_lbl.get(key, empty)
            else:
                g, W, H = gts_txt.get(key, (empty, 640, 512))
                if gt_mode == "gt_clip":
                    g = clip_boxes(g, W, H)
            tps.append(matcher(b, g)); confs.append(c); ng += len(g)
        tp, cf = np.concatenate(tps), np.concatenate(confs)
        m = summarize(tp, cf, ng) if engine == "ultra" else numpy_summary(tp, cf, ng)
        return dict(n_gt=ng, n_pred=len(cf), **{k: round(100 * m[k], 2) for k in ("P", "R", "mAP50", "mAP50_95")})

    gts_txt = {k: (v[0].get(k[1], np.zeros((0, 4), np.float32)), v[1], v[2]) for k, v in gts_txt.items()}
    variants = {
        "A current (gt.txt clipped, fp32)": dict(),
        "B GT from YOLO label .txt": dict(gt_mode="label"),
        "C gt.txt NOT clipped": dict(gt_mode="gt_raw"),
        "D Ultralytics matching code": dict(matcher=match_ultra),
        "E numpy AP engine": dict(engine="numpy"),
        "F fp16 predictions": dict(half=True),
        "G fp16 + label .txt + Ultra matching": dict(half=True, gt_mode="label", matcher=match_ultra),
        "H GT of frame f-1": dict(shift=-1),
        "I GT of frame f+1": dict(shift=+1),
    }
    rows = [dict(Variant=k, **run(**v)) for k, v in variants.items()]
    u = model.val(data=str(YOLO_DIR / n / "data.yaml"), split="val", imgsz=640, batch=16, conf=0.001, iou=0.7,
                  device=dev, plots=False, verbose=False, project=str(RESULTS / "fusion" / "_val"),
                  name=n, exist_ok=True)
    rows.append(dict(Variant="Ultralytics val (target)", n_gt=None, n_pred=None, P=round(100 * u.box.mp, 2),
                     R=round(100 * u.box.mr, 2), mAP50=round(100 * u.box.map50, 2),
                     mAP50_95=round(100 * u.box.map, 2)))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n========== EVALUATOR DIAGNOSIS:", n, "==========")
    print(df.to_string(index=False))
    df.to_csv(RESULTS / "fusion" / f"11_diagnose_{n}.csv", index=False)


if __name__ == "__main__":
    main()
