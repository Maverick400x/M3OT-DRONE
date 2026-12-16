import os, shutil, configparser
import pandas as pd
import cv2
from config import ROOT, YOLO_DIR, RESULTS, SUBSETS, IMAGE_MODE, name, label, list_seqs, list_imgs


def image_size(seq):
    ini = seq / "seqinfo.ini"
    if ini.exists():
        c = configparser.ConfigParser(); c.read(ini)
        if c.has_section("Sequence"):
            w, h = int(c["Sequence"].get("imWidth", 0)), int(c["Sequence"].get("imHeight", 0))
            if w and h:
                return w, h
    h, w = cv2.imread(str(list_imgs(seq)[0])).shape[:2]
    return w, h


def read_gt(seq):
    g = pd.read_csv(seq / "gt" / "gt.txt", header=None, sep=r"[,\s]+", engine="python").iloc[:, :7]
    g.columns = ["frame", "tid", "x", "y", "w", "h", "flag"][: g.shape[1]]
    return g[g.flag != 0] if "flag" in g else g      # 'not ignored' == 0 -> ignored


def link(src, dst):
    if dst.exists():
        return
    if IMAGE_MODE == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            raise SystemExit("Hard links are not supported on this drive (exFAT/FAT32?). "
                             'Set IMAGE_MODE = "inplace" in config.py and run again.')
    shutil.copy2(src, dst)


def convert(d, m):
    n, stats = name(d, m), []
    for split in ("train", "val", "test"):
        seqs = list_seqs(d, m, split)
        if not seqs:
            continue
        inplace = IMAGE_MODE == "inplace"
        if not inplace:
            (YOLO_DIR / n / "images" / split).mkdir(parents=True, exist_ok=True)
            (YOLO_DIR / n / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        img_list = []
        for seq in seqs:
            W, H = image_size(seq)
            by_f = {f: q for f, q in read_gt(seq).groupby("frame")}
            for img in list_imgs(seq):
                stem = f"{seq.name}_{img.stem}"
                if inplace:
                    img_list.append(str(img.resolve()))
                    label_file = img.with_suffix(".txt")                       # next to the image
                else:
                    link(img, YOLO_DIR / n / "images" / split / f"{stem}{img.suffix}")
                    label_file = YOLO_DIR / n / "labels" / split / f"{stem}.txt"
                lines = []
                for b in by_f.get(int(img.stem), pd.DataFrame()).itertuples():
                    x1, y1 = max(b.x, 0), max(b.y, 0)
                    x2, y2 = min(b.x + b.w, W), min(b.y + b.h, H)
                    if x2 - x1 >= 1 and y2 - y1 >= 1:
                        lines.append(f"0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
                label_file.write_text("\n".join(lines))
                n_img += 1; n_box += len(lines)
        if inplace:
            (YOLO_DIR / n).mkdir(parents=True, exist_ok=True)
            (YOLO_DIR / n / f"{split}.txt").write_text("\n".join(img_list) + "\n")
        stats.append(dict(subset=label(d, m), split=split, sequences=len(seqs), images=n_img, boxes=n_box))
    sets = ("train.txt", "val.txt", "test.txt") if IMAGE_MODE == "inplace" else ("images/train", "images/val", "images/test")
    (YOLO_DIR / n / "data.yaml").write_text(
        f"path: {(YOLO_DIR / n).resolve().as_posix()}\ntrain: {sets[0]}\nval: {sets[1]}\n"
        f"test: {sets[2]}\nnames:\n  0: vehicle\n")
    return stats


if __name__ == "__main__":
    print("ROOT:", ROOT, "exists:", ROOT.exists(), "| IMAGE_MODE:", IMAGE_MODE)
    if IMAGE_MODE == "inplace" and any(p.lower() in ("images", "labels") for p in ROOT.resolve().parts):
        raise SystemExit("ROOT path contains a folder named 'images'/'labels' - YOLO would look for labels "
                         'in the wrong place. Move the dataset or use IMAGE_MODE = "copy".')
    rows = [r for d, m in SUBSETS for r in convert(d, m)]
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "01_yolo_conversion.csv", index=False)
    print(df.to_string(index=False))
    print("\nPaper: 4,315 train / 600 val / 480 test images per subset")
