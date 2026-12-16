"""
Paired RGB-IR dataset for M3OT (used by 07/08/09).

Each sample = RGB frame f of sequence d-XX + IR frame f+ir_shift of sequence d-XXT (same drone, same scene).
Labels come from one modality's gt.txt (default IR, since the RGB/IR boxes are offset by ~5-8 px).
Geometric augmentation (flip, paired mosaic) is applied identically to both images;
photometric augmentation (brightness/contrast) independently per modality.
Returns numpy arrays; the torch collate function is at the bottom.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import ROOT, IMG_EXT


def read_boxes(seq):
    """frame -> (N,4) xyxy float32, rows with 'not ignored' == 0 removed."""
    g = pd.read_csv(seq / "gt" / "gt.txt", header=None, sep=r"[,\s]+", engine="python").iloc[:, :7]
    g.columns = ["frame", "tid", "x", "y", "w", "h", "flag"][: g.shape[1]]
    if "flag" in g:
        g = g[g.flag != 0]
    out = {}
    for f, q in g.groupby("frame"):
        b = q[["x", "y", "w", "h"]].to_numpy(np.float32)
        b[:, 2:] += b[:, :2]
        out[int(f)] = b
    return out


def clip_boxes(b, W, H):
    """Clip xyxy boxes to the image and drop those < 1 px (same rule as the YOLO labels from 01)."""
    if len(b) == 0:
        return b
    b = b.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
    return b[((b[:, 2] - b[:, 0]) >= 1) & ((b[:, 3] - b[:, 1]) >= 1)]


def frames(seq):
    return {int(p.stem): p for p in (seq / "img1").iterdir() if p.suffix.lower() in IMG_EXT}


def pair_sequences(drone, split):
    """[(rgb_seq, ir_seq), ...] for one drone and split."""
    rdir, idir = ROOT / str(drone) / "rgb" / split, ROOT / str(drone) / "ir" / split
    pairs = []
    if not rdir.exists():
        return pairs
    for rs in sorted(p for p in rdir.iterdir() if (p / "img1").exists()):
        irs = idir / f"{rs.name}T"
        if (irs / "img1").exists():
            pairs.append((rs, irs))
    return pairs


class PairedM3OT:
    # Ultralytics default hyperparameters (what the single-modality baselines were trained with)
    AUG_DEFAULT = dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
                       fliplr=0.5, flipud=0.0)

    def __init__(self, drone, split, label_mod="ir", augment=False, mosaic=0.0, ir_shift=0,
                 size=(512, 640), trim_unlabeled_tail=False, aug="ultra", **hyp):
        """aug='ultra': Ultralytics-style (random scale/translate + HSV), same geometry for RGB and IR.
        aug='basic': the first version (flips + brightness/contrast only).  hyp overrides AUG_DEFAULT."""
        self.size, self.augment, self.mosaic, self.aug = size, augment, mosaic, aug
        self.hyp = {**self.AUG_DEFAULT, **{k: v for k, v in hyp.items() if v is not None}}
        self.items = []                      # (rgb_path, ir_path, boxes_xyxy, seq_name, frame)
        for rs, irs in pair_sequences(drone, split):
            rf, irf = frames(rs), frames(irs)
            lab = read_boxes(irs if label_mod == "ir" else rs)
            last = max(lab) if lab else 0
            for f in sorted(rf):
                fi = f + ir_shift
                if fi not in irf:
                    continue
                key = fi if label_mod == "ir" else f
                if trim_unlabeled_tail and key > last:
                    continue
                self.items.append((rf[f], irf[fi], lab.get(key, np.zeros((0, 4), np.float32)), rs.name, f))
        if not self.items:
            raise RuntimeError(f"No paired frames for drone {drone} / {split} under {ROOT}")

    def __len__(self):
        return len(self.items)

    # ------------------------------------------------------------------ loading
    def _load(self, i):
        rp, ip, boxes, _, _ = self.items[i]
        rgb = cv2.imread(str(rp), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(ip), cv2.IMREAD_COLOR)            # thermal stored as 3-channel
        if rgb is None or ir is None:
            raise FileNotFoundError(f"cannot read {rp} or {ip}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        ir = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)
        H, W = self.size
        boxes = boxes.copy()
        h0, w0 = ir.shape[:2]                                  # labels are in label-image pixels
        if (h0, w0) != (H, W):
            boxes[:, [0, 2]] *= W / w0
            boxes[:, [1, 3]] *= H / h0
        boxes = clip_boxes(boxes, W, H)
        if rgb.shape[:2] != (H, W):
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        if ir.shape[:2] != (H, W):
            ir = cv2.resize(ir, (W, H), interpolation=cv2.INTER_LINEAR)
        return rgb, ir, boxes

    # ------------------------------------------------------------------ augmentation
    def _mosaic(self, i):
        H, W = self.size
        idx = [i] + random.choices(range(len(self)), k=3)
        cr = np.full((2 * H, 2 * W, 3), 114, np.uint8)
        ci = np.full((2 * H, 2 * W, 3), 114, np.uint8)
        allb = []
        for k, j in enumerate(idx):
            r, ir, b = self._load(j)
            oy, ox = (k // 2) * H, (k % 2) * W
            cr[oy:oy + H, ox:ox + W], ci[oy:oy + H, ox:ox + W] = r, ir
            if len(b):
                allb.append(b + np.array([ox, oy, ox, oy], np.float32))
        b = np.concatenate(allb) if allb else np.zeros((0, 4), np.float32)
        y0, x0 = random.randint(H // 4, 3 * H // 4), random.randint(W // 4, 3 * W // 4)
        cr, ci = cr[y0:y0 + H, x0:x0 + W].copy(), ci[y0:y0 + H, x0:x0 + W].copy()
        if len(b):
            area0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            b = b - np.array([x0, y0, x0, y0], np.float32)
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
            w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
            keep = (w >= 2) & (h >= 2) & (w * h >= 0.3 * area0)
            b = b[keep]
        return cr, ci, b

    def _affine(self, rgb, ir, b):
        """Random scale / translate / rotate (Ultralytics random_perspective without shear/perspective).
        The SAME matrix is applied to RGB and IR so the pair keeps its natural offset."""
        h = self.hyp
        H, W = rgb.shape[:2]
        C = np.eye(3); C[0, 2], C[1, 2] = -W / 2, -H / 2
        R = np.eye(3)
        R[:2] = cv2.getRotationMatrix2D((0, 0), random.uniform(-h["degrees"], h["degrees"]),
                                        random.uniform(1 - h["scale"], 1 + h["scale"]))
        T = np.eye(3)
        T[0, 2] = random.uniform(0.5 - h["translate"], 0.5 + h["translate"]) * W
        T[1, 2] = random.uniform(0.5 - h["translate"], 0.5 + h["translate"]) * H
        M = (T @ R @ C)[:2]
        rgb = cv2.warpAffine(rgb, M, (W, H), borderValue=(114, 114, 114))
        ir = cv2.warpAffine(ir, M, (W, H), borderValue=(114, 114, 114))
        if len(b):
            n = len(b)
            pts = np.ones((n * 4, 3), np.float32)
            pts[:, :2] = b[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
            pts = (pts @ M.T).reshape(n, 8)
            xs, ys = pts[:, [0, 2, 4, 6]], pts[:, [1, 3, 5, 7]]
            nb = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], 1).astype(np.float32)
            nb[:, [0, 2]] = nb[:, [0, 2]].clip(0, W)
            nb[:, [1, 3]] = nb[:, [1, 3]].clip(0, H)
            s = abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])            # area scale of the transform
            w0, h0 = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
            w1, h1 = nb[:, 2] - nb[:, 0], nb[:, 3] - nb[:, 1]
            ar = np.maximum(w1 / (h1 + 1e-16), h1 / (w1 + 1e-16))
            keep = (w1 > 2) & (h1 > 2) & (w1 * h1 / (w0 * h0 * s + 1e-16) > 0.1) & (ar < 100)
            b = nb[keep]
        return rgb, ir, b

    def _hsv(self, img):
        """Ultralytics augment_hsv (on an RGB-ordered uint8 image). On thermal only V really matters."""
        h = self.hyp
        r = np.random.uniform(-1, 1, 3) * [h["hsv_h"], h["hsv_s"], h["hsv_v"]] + 1
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
        x = np.arange(0, 256, dtype=r.dtype)
        lut_h = ((x * r[0]) % 180).astype(np.uint8)
        lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
        lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
        hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    @staticmethod
    def _photometric(img):
        a = random.uniform(0.75, 1.25)                         # contrast
        bshift = random.uniform(-25, 25)                       # brightness
        return np.clip(img.astype(np.float32) * a + bshift, 0, 255).astype(np.uint8)

    def __getitem__(self, i):
        if self.augment and random.random() < self.mosaic:
            rgb, ir, b = self._mosaic(i)
        else:
            rgb, ir, b = self._load(i)
        if self.augment:
            H, W = rgb.shape[:2]
            ultra = self.aug == "ultra"
            if ultra:
                rgb, ir, b = self._affine(rgb, ir, b)
            if random.random() < (self.hyp["fliplr"] if ultra else 0.5):     # horizontal flip (both)
                rgb, ir = rgb[:, ::-1].copy(), ir[:, ::-1].copy()
                if len(b):
                    b[:, [0, 2]] = W - b[:, [2, 0]]
            if random.random() < (self.hyp["flipud"] if ultra else 0.5):     # vertical flip
                rgb, ir = rgb[::-1].copy(), ir[::-1].copy()
                if len(b):
                    b[:, [1, 3]] = H - b[:, [3, 1]]
            if ultra:                                          # colour jitter, independent per modality
                rgb, ir = self._hsv(rgb), self._hsv(ir)
            else:
                rgb, ir = self._photometric(rgb), self._photometric(ir)
        return rgb, ir, b.astype(np.float32)

    def meta(self, i):
        return self.items[i][3], self.items[i][4]


# ---------------------------------------------------------------------- torch collate
def collate(batch):
    """-> rgb (B,3,H,W) float 0-1, ir (B,3,H,W), dict(batch_idx, cls, bboxes[norm xywh]), boxes list."""
    import torch
    rgbs, irs, bi, cls, bb, raw = [], [], [], [], [], []
    for k, (rgb, ir, b) in enumerate(batch):
        H, W = rgb.shape[:2]
        rgbs.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))))
        irs.append(torch.from_numpy(np.ascontiguousarray(ir.transpose(2, 0, 1))))
        raw.append(torch.from_numpy(b))
        if len(b):
            xywh = np.stack([(b[:, 0] + b[:, 2]) / 2 / W, (b[:, 1] + b[:, 3]) / 2 / H,
                             (b[:, 2] - b[:, 0]) / W, (b[:, 3] - b[:, 1]) / H], 1)
            bi.append(torch.full((len(b),), k, dtype=torch.float32))
            cls.append(torch.zeros((len(b), 1), dtype=torch.float32))
            bb.append(torch.from_numpy(xywh.astype(np.float32)))
    targets = dict(batch_idx=torch.cat(bi) if bi else torch.zeros(0),
                   cls=torch.cat(cls) if cls else torch.zeros((0, 1)),
                   bboxes=torch.cat(bb) if bb else torch.zeros((0, 4)))
    return torch.stack(rgbs).float() / 255, torch.stack(irs).float() / 255, targets, raw
