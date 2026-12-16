"""Shared settings for the M3OT paper reproduction (Scientific Data 12:1927, 2025).
Edit ROOT / WORK only. Everything else follows the paper's 'Technical Validation' section."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("M3OT_ROOT", r"E:\M3OT"))     # contains 1, 2, Annotations
WORK = Path(os.environ.get("M3OT_WORK", r"E:\RA\RA_3\paper_repro"))  # outputs

SUBSETS = [("1", "rgb"), ("1", "ir"), ("2", "rgb"), ("2", "ir")]     # trained separately (paper)
TRACKERS = ["bytetrack", "ocsort", "deepocsort", "imprassoc"]        # the 4 BoxMOT trackers (paper)
EVAL_SPLIT = "val"                                                     # Table 4 is reported on val

# YOLOv8-n training (paper): 300 epochs, batch 32, Adam, lr 0.001, weight decay 0.0005, momentum 0.937
MODEL, EPOCHS, BATCH, IMGSZ = "yolov8n.pt", 300, 32, 640
OPTIM = dict(optimizer="Adam", lr0=0.001, weight_decay=0.0005, momentum=0.937)
WORKERS = 2          # fewer worker processes = less RAM (0 if training hangs on Windows)
DEVICE = 0           # 0 = first GPU (RTX A2000), "cpu" if no GPU
CACHE = False        # read images from disk; "ram" ran out of memory on this PC (15.7 GB)

DET_CONF = 0.1                       # detections passed to trackers (not stated in the paper)
REID = "osnet_x0_25_msmt17.pt"       # BoxMOT default ReID for Deep OC-SORT / ImprAssoc

# How YOLO sees the images:
#  "inplace" (default): no copying - YOLO label .txt files are written next to each image in img1/,
#                       and YOLO gets a list of image paths. Works on any drive (exFAT/FAT32/NTFS), 0 extra space.
#  "link": hard links into WORK/yolo (NTFS only).   "copy": full copy into WORK/yolo (~10+ GB).
IMAGE_MODE = "inplace"

YOLO_DIR = WORK / "yolo"
RUNS = WORK / "runs_det"
TRACK_DIR = WORK / "trackeval"
RESULTS = WORK / "results"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

def name(d, m):
    return f"d{d}_{m}"

def label(d, m):
    return f"Drone {d} {'RGB' if m == 'rgb' else 'Thermal'}"

def list_seqs(d, m, split):
    s = ROOT / d / m / split
    return sorted(p for p in s.iterdir() if (p / "img1").exists()) if s.exists() else []

def list_imgs(seq):
    return sorted(p for p in (seq / "img1").iterdir() if p.suffix.lower() in IMG_EXT)