"""Step 3 - Run the 4 BoxMOT trackers (ByteTrack, OC-SORT, Deep OC-SORT, ImprAssoc) on top of the
trained YOLOv8-n detector, on the val split, and write MOTChallenge results in TrackEval layout.
Run:  python 03_track_boxmot.py                      (all trackers available in the installed BoxMOT)
      python 03_track_boxmot.py imprassoc            (only the listed trackers, e.g. from an older BoxMOT env)
Trackers missing from the installed BoxMOT (e.g. ImprAssoc in BoxMOT >= 16) are skipped with a warning."""
import configparser, inspect, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import boxmot
from ultralytics import YOLO
from config import (RUNS, TRACK_DIR, RESULTS, SUBSETS, TRACKERS, EVAL_SPLIT, IMGSZ, DEVICE, DET_CONF, REID,
                    name, label, list_seqs, list_imgs)

CLASSES = {"bytetrack": ["ByteTrack", "BYTETracker"], "ocsort": ["OcSort", "OCSort"],
           "deepocsort": ["DeepOcSort", "DeepOCSort"], "imprassoc": ["ImprAssocTrack", "ImprAssoc"]}
DEV = torch.device("cuda:0" if torch.cuda.is_available() and DEVICE != "cpu" else "cpu")


def tracker_class(t):
    cls = next((getattr(boxmot, c) for c in CLASSES[t] if hasattr(boxmot, c)), None)
    if cls is None:                                   # case-insensitive fallback
        key = t.lower().replace("-", "").replace("_", "")
        cls = next((getattr(boxmot, n) for n in dir(boxmot)
                    if n.lower().startswith(key) and isinstance(getattr(boxmot, n), type)), None)
    return cls


def make_tracker(t):
    cls = tracker_class(t)
    if cls is None:
        raise ImportError(f"{t} not found in boxmot {getattr(boxmot, '__version__', '?')}")
    p = inspect.signature(cls.__init__).parameters
    opts = {"reid_weights": Path(REID), "model_weights": Path(REID), "device": DEV,
            "half": DEV.type == "cuda", "fp16": DEV.type == "cuda", "per_class": False}
    return cls(**{k: v for k, v in opts.items() if k in p})


def write_gt(seq, dst, n_frames):
    """Copy gt.txt into TrackEval layout (class column set to 1 = single evaluated class)."""
    (dst / "gt").mkdir(parents=True, exist_ok=True)
    rows = []
    for line in open(seq / "gt" / "gt.txt"):
        p = [v for v in line.strip().replace(" ", "").split(",") if v]
        if len(p) < 6:
            continue
        p += ["1"] * (9 - len(p)); p[7] = p[8] = "1"
        rows.append(",".join(p[:9]))
    (dst / "gt" / "gt.txt").write_text("\n".join(rows) + "\n")
    W = H = 0
    if (seq / "seqinfo.ini").exists():
        c = configparser.ConfigParser(); c.read(seq / "seqinfo.ini")
        if c.has_section("Sequence"):
            W, H = c["Sequence"].get("imWidth", 640), c["Sequence"].get("imHeight", 512)
    (dst / "seqinfo.ini").write_text(f"[Sequence]\nname={seq.name}\nimDir=img1\nframeRate=10\n"
                                     f"seqLength={n_frames}\nimWidth={W or 640}\nimHeight={H or 512}\nimExt=.png\n")


def main():
    wanted = [a.lower() for a in sys.argv[1:]] or TRACKERS
    trackers = []
    for t in wanted:
        if t not in CLASSES:
            print(f"[!] unknown tracker '{t}' (choose from {list(CLASSES)})")
        elif tracker_class(t) is None:
            print(f"[!] {t} is not available in boxmot {getattr(boxmot, '__version__', '?')} - skipped")
        else:
            trackers.append(t)
    if not trackers:
        raise SystemExit("No available trackers to run.")
    print("Running trackers:", ", ".join(trackers))
    log = []
    for d, m in SUBSETS:
        w = RUNS / name(d, m) / "weights" / "best.pt"
        if not w.exists():
            print(f"[skip] {name(d, m)}: no weights"); continue
        bench = f"M3OT_{name(d, m)}-{EVAL_SPLIT}"
        model, seqs = YOLO(str(w)), list_seqs(d, m, EVAL_SPLIT)
        for seq in seqs:
            imgs = list_imgs(seq)
            write_gt(seq, TRACK_DIR / "gt" / bench / seq.name, len(imgs))
            dets = []                                             # detect once, reuse for all trackers
            for p in imgs:
                b = model.predict(str(p), conf=DET_CONF, imgsz=IMGSZ, device=DEVICE, verbose=False)[0].boxes
                dets.append(np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                       b.cls.cpu().numpy()[:, None]]).astype(np.float32) if len(b)
                            else np.empty((0, 6), np.float32))
            for t in trackers:
                tracker, lines, t0 = make_tracker(t), [], time.time()
                for p, det in zip(imgs, dets):
                    out = tracker.update(det, cv2.imread(str(p)))
                    for r in (out if out is not None else []):
                        x1, y1, x2, y2, tid, c = r[:6]
                        lines.append(f"{int(p.stem)},{int(tid)},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},{c:.3f},-1,-1,-1")
                td = TRACK_DIR / "trackers" / bench / t / "data"
                td.mkdir(parents=True, exist_ok=True)
                (td / f"{seq.name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                log.append(dict(subset=label(d, m), seq=seq.name, tracker=t, frames=len(imgs),
                                fps=round(len(imgs) / (time.time() - t0), 1)))
            print(f"{label(d, m)} {seq.name}: {len(imgs)} frames, {len(trackers)} trackers")
        (TRACK_DIR / "gt" / "seqmaps").mkdir(parents=True, exist_ok=True)
        (TRACK_DIR / "gt" / "seqmaps" / f"{bench}.txt").write_text("name\n" + "\n".join(s.name for s in seqs) + "\n")
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = "_".join(trackers) if sys.argv[1:] else "all"
    pd.DataFrame(log).to_csv(RESULTS / f"03_tracking_log_{tag}.csv", index=False)
    print(pd.DataFrame(log).to_string(index=False))


if __name__ == "__main__":
    main()
