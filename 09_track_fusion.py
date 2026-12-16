r"""
Step 9 - Track with the fused RGB-IR detector and compare with the single-modality tracking baselines.

For one fusion run (<WORK>\runs_fusion\<run>\best.pt):
  fused detections on every val RGB-IR pair -> ByteTrack / OC-SORT / Deep OC-SORT (BoxMOT)
  -> TrackEval HOTA / IDF1 / MOTA (ground truth = the run's label modality, IR by default)
  -> table next to the RGB-only and IR-only results of 04_eval_trackeval.py

Run:  C:\ra3env\Scripts\python.exe 09_track_fusion.py d1_c2former_P3-P4
      C:\ra3env\Scripts\python.exe 09_track_fusion.py d1_c2former_P3-P4 bytetrack ocsort
Output: <WORK>\results\fusion\09_tracking_<run>.csv
"""
import importlib.util
import sys
import time

import pandas as pd
import torch

from config import WORK, RESULTS, TRACK_DIR, EVAL_SPLIT, TRACKERS
from paired_data import PairedM3OT, pair_sequences, frames
from c2former_yolo import load_checkpoint
from fusion_utils import detect_pair

DET_CONF = 0.1


def load_module(fname, alias):
    spec = importlib.util.spec_from_file_location(alias, fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    run = sys.argv[1]
    t03 = load_module("03_track_boxmot.py", "t03")
    t04 = load_module("04_eval_trackeval.py", "t04")
    wanted = [t.lower() for t in sys.argv[2:]] or TRACKERS
    trackers = [t for t in wanted if t in t03.CLASSES and t03.tracker_class(t) is not None]
    skipped = [t for t in wanted if t not in trackers]
    if skipped:
        print("[!] not available, skipped:", ", ".join(skipped))

    rd = WORK / "runs_fusion" / run
    args = dict(l.split(":", 1) for l in (rd / "args.txt").read_text().splitlines() if ":" in l)
    args = {k.strip(): v.strip() for k, v in args.items()}
    drone, lab, shift = args.get("drone", "1"), args.get("label_mod", "ir"), int(args.get("ir_shift", 0))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(rd / "best.pt", dev)
    print(f"{run}: drone {drone}, labels {lab}, best epoch {ck.get('best_epoch', '?')}, trackers {trackers}")

    bench = f"M3OT_{run}"
    ds = PairedM3OT(drone, EVAL_SPLIT, lab, augment=False, ir_shift=shift)
    seqs = {}
    for k, it in enumerate(ds.items):
        seqs.setdefault(it[3], []).append(k)
    seq_map = {rs.name: (rs, irs) for rs, irs in pair_sequences(drone, EVAL_SPLIT)}
    names = []
    for sname, idxs in seqs.items():
        rs, irs = seq_map[sname]
        gt_seq = irs if lab == "ir" else rs
        n_frames = len(frames(gt_seq))
        out_name = gt_seq.name
        names.append(out_name)
        t03.write_gt(gt_seq, TRACK_DIR / "gt" / f"{bench}-{EVAL_SPLIT}" / out_name, n_frames)
        dets, imgs = [], []
        t0 = time.time()
        for k in idxs:
            rgb, ir, _ = ds._load(k)
            dets.append(detect_pair(model, rgb, ir, dev, conf=DET_CONF))
            f = ds.items[k][4]
            imgs.append((f + shift if lab == "ir" else f, ir[:, :, ::-1].copy()))   # BGR IR for ReID
        print(f"  {sname}: detected {len(idxs)} pairs in {time.time() - t0:.0f}s")
        for t in trackers:
            tr, lines = t03.make_tracker(t), []
            for (fr, img), det in zip(imgs, dets):
                outp = tr.update(det, img)
                for r in (outp if outp is not None else []):
                    x1, y1, x2, y2, tid, c = r[:6]
                    lines.append(f"{int(fr)},{int(tid)},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},{c:.3f},-1,-1,-1")
            td = TRACK_DIR / "trackers" / f"{bench}-{EVAL_SPLIT}" / t / "data"
            td.mkdir(parents=True, exist_ok=True)
            (td / f"{out_name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            print(f"    {t}: {len(lines)} track boxes")
    (TRACK_DIR / "gt" / "seqmaps").mkdir(parents=True, exist_ok=True)
    (TRACK_DIR / "gt" / "seqmaps" / f"{bench}-{EVAL_SPLIT}.txt").write_text("name\n" + "\n".join(names) + "\n")

    scores = t04.evaluate(bench)
    rows = [dict(Model=f"{run} (RGB+IR)", Tracker=t04.NAMES[t], HOTA=round(h, 1), IDF1=round(i, 1),
                 MOTA=round(m, 1)) for t, (h, i, m) in scores.items()]
    base = RESULTS / "04_table4_ours_vs_paper.csv"
    if base.exists():
        b = pd.read_csv(base)
        b = b[b.UAV == f"Drone {drone}"]
        for _, r in b.iterrows():
            for mod, lab_m in (("RGB", "RGB only"), ("Th", "IR only")):
                if pd.notna(r.get(f"{mod}_HOTA")):
                    rows.append(dict(Model=f"YOLOv8-n {lab_m} (baseline)", Tracker=r["Tracker"],
                                     HOTA=r[f"{mod}_HOTA"], IDF1=r[f"{mod}_IDF1"], MOTA=r[f"{mod}_MOTA"]))
    df = pd.DataFrame(rows).sort_values(["Tracker", "HOTA"], ascending=[True, False])
    out = RESULTS / "fusion"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"09_tracking_{run}.csv", index=False)
    print(f"\n================ TRACKING: {run} vs baselines (Drone {drone}, {EVAL_SPLIT}) ================")
    print(df.to_string(index=False))
    print("Saved to", out)


if __name__ == "__main__":
    main()
