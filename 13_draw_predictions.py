# 13_draw_predictions.py
# Saves contact sheets: green prediction boxes with "vehicle 0.xx" scores,
# RGB and IR panels side by side, 16 frames per sheet.
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from config import WORK
from paired_data import PairedM3OT, collate
from fusion_utils import detect_pair
from c2former_yolo import load_checkpoint

GREEN = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_bgr(t):
    # t: CHW float tensor in 0..1 (RGB or IR), returns HWC uint8 BGR
    a = (t.detach().cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    if a.ndim == 2 or a.shape[2] == 1:
        a = cv2.cvtColor(a.reshape(a.shape[0], a.shape[1]), cv2.COLOR_GRAY2BGR)
    else:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(a)


def draw_preds(img, dets):
    for d in dets:
        x1, y1, x2, y2, conf = float(d[0]), float(d[1]), float(d[2]), float(d[3]), float(d[4])
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, GREEN, 2)
        label = f"vehicle {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        y = max(p1[1] - 2, th + 4)
        cv2.rectangle(img, (p1[0], y - th - 4), (p1[0] + tw + 4, y), GREEN, -1)
        cv2.putText(img, label, (p1[0] + 2, y - 2), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def frame_name(ds, i):
    frames = getattr(ds, "frames", None)  # CHECK: attribute holding frame paths
    if frames is not None:
        return Path(str(frames[i])).stem
    return f"{i:06d}"


def make_cell(rgb_img, ir_img, dets, label):
    rgb_img = draw_preds(rgb_img.copy(), dets)
    ir_img = draw_preds(ir_img.copy(), dets)
    pair = np.hstack([rgb_img, np.full((rgb_img.shape[0], 6, 3), 128, np.uint8), ir_img])
    cv2.putText(pair, label, (6, 22), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return pair


def grid(cells, cols=4):
    h, w = cells[0].shape[:2]
    rows = []
    for r in range(0, len(cells), cols):
        row = cells[r:r + cols]
        while len(row) < cols:
            row.append(np.full((h, w, 3), 128, np.uint8))
        rows.append(np.hstack([np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255) for c in row]))
    return np.vstack(rows)


def find_pair(batch):
    # collate() may return a dict or a tuple; take the two (B,3,H,W) image tensors in order
    if isinstance(batch, dict):
        return batch["rgb"], batch["ir"]
    imgs = [x for x in batch if torch.is_tensor(x) and x.ndim == 4 and x.shape[1] in (1, 3)]
    if len(imgs) < 2:
        raise RuntimeError(f"could not find rgb/ir in collate output: {[type(x).__name__ for x in batch]}")
    return imgs[0], imgs[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--drone", type=int, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=32, help="frames sampled evenly across the split")
    ap.add_argument("--per-sheet", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default="0")
    ap.add_argument("--sheets", action="store_true", help="also save contact sheets")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)
    out_root = Path(WORK) / "results" / "fusion" / "pred_images"

    for run in args.runs:
        ckpt = Path(WORK) / "runs_fusion" / run / "best.pt"
        out = load_checkpoint(str(ckpt), device)
        model = next(o for o in (out if isinstance(out, tuple) else (out,)) if hasattr(o, "eval"))
        model = model.eval()
        ds = PairedM3OT(drone=args.drone, split=args.split, label_mod="ir", augment=False)

        idx = np.linspace(0, len(ds) - 1, min(args.n, len(ds))).astype(int)
        out_dir = out_root / f"d{args.drone}_{run}_{args.split}"
        out_dir.mkdir(parents=True, exist_ok=True)

        cells, sheet_no = [], 1
        for i in idx:
            rgb_b, ir_b = find_pair(collate([ds[int(i)]]))
            # detect_pair takes single HWC uint8 numpy images; keep the dataset's channel order
            rgb_np = (rgb_b[0].detach().cpu().permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            ir_np = (ir_b[0].detach().cpu().permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            with torch.no_grad():
                res = detect_pair(model, rgb_np, ir_np, device, args.conf, args.iou)  # CHECK
            dets = res[0] if isinstance(res, (list, tuple)) else res  # CHECK: per-image detections
            dets = dets.cpu().numpy() if torch.is_tensor(dets) else np.asarray(dets)

            rgb_img = to_bgr(rgb_b[0])
            ir_img = to_bgr(ir_b[0])
            name = frame_name(ds, int(i))
            cell = make_cell(rgb_img, ir_img, dets, f"{name}  n={len(dets)}")
            cv2.imwrite(str(out_dir / f"{name}.jpg"), cell)  # one image per frame
            if args.sheets:
                cells.append(cell)
                if len(cells) == args.per_sheet:
                    cv2.imwrite(str(out_dir / f"sheet_{sheet_no:02d}.jpg"), grid(cells))
                    cells, sheet_no = [], sheet_no + 1
        if args.sheets and cells:
            cv2.imwrite(str(out_dir / f"sheet_{sheet_no:02d}.jpg"), grid(cells))
        print(f"saved sheets for {run} -> {out_dir}")


if __name__ == "__main__":
    main()
