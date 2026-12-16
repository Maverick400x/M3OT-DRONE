r"""
Step 6 - Detection report for every trained subset (best.pt on the val split):
  * detection scores  : P, R, F1, detection accuracy, mAP50, mAP50-95 (+ TP / FP / FN counts)
  * confusion matrix  : vehicle vs background (TP, FP, FN) at confidence >= 0.25 (separate val run),
                        counts and percentages; mAP/P/R/F1 use the standard conf 0.001 run
  * learning curves   : box/cls/dfl loss (train & val) and P / R / mAP50 / mAP50-95 per epoch

Outputs in <WORK>\results\detection_report:
  06_detection_scores.csv / .md     one row per subset
  06_confusion_matrices.png         2x2 matrix per subset (counts + %)
  06_learning_curves.png            all subsets, losses + metrics per epoch
  <subset>_learning_curves.png      per-subset learning curves (paper figure)
  ultralytics_val\<subset>\         Ultralytics' own confusion_matrix.png, PR/F1 curves

Run (CPU is safe while another model is training on the GPU):
  C:\ra3env\Scripts\python.exe 06_detection_report.py
  C:\ra3env\Scripts\python.exe 06_detection_report.py --device 0      (GPU, when nothing else is training)
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import YOLO_DIR, RUNS, RESULTS, SUBSETS, IMGSZ, EVAL_SPLIT, name, label

OUT = RESULTS / "detection_report"
COLORS = {"d1_rgb": "#1f77b4", "d1_ir": "#d62728", "d2_rgb": "#2ca02c", "d2_ir": "#ff7f0e"}
M = {"P": "metrics/precision(B)", "R": "metrics/recall(B)",
     "mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)"}


def pct(x):
    return round(100 * float(x), 2)


def det_acc(p, r):
    return 1 / (1 / p + 1 / r - 1) if p > 0 and r > 0 else 0.0


# ------------------------------------------------------------------ scores + confusion matrix
def evaluate(n, device, conf, cm_conf):
    from ultralytics import YOLO
    w = RUNS / n / "weights" / "best.pt"
    common = dict(data=str(YOLO_DIR / n / "data.yaml"), split=EVAL_SPLIT, imgsz=IMGSZ, batch=16,
                  device=device, verbose=False, project=str(OUT / "ultralytics_val"), exist_ok=True)
    # 1) standard metrics (mAP needs the full ranked list -> conf 0.001)
    r = YOLO(str(w)).val(conf=conf, plots=True, name=n, **common)
    # 2) confusion matrix at a deployment threshold (conf 0.25), separate run
    r_cm = YOLO(str(w)).val(conf=cm_conf, plots=True, name=f"{n}_conf{cm_conf}", **common)
    p, rc = float(np.mean(r.box.p)), float(np.mean(r.box.r))          # at the max-F1 confidence
    f1 = float(np.mean(r.box.f1)) if hasattr(r.box, "f1") else 2 * p * rc / (p + rc)
    row = {"Subset": label(*SUB[n]), "run": n,
           "Precision %": pct(p), "Recall %": pct(rc), "F1 %": pct(f1), "Det. accuracy %": pct(det_acc(p, rc)),
           "mAP50 %": pct(r.box.map50), "mAP50-95 %": pct(r.box.map), "mAP75 %": pct(r.box.map75)}
    cm = getattr(r_cm, "confusion_matrix", None)
    mat = np.asarray(cm.matrix) if cm is not None and hasattr(cm, "matrix") else None
    if mat is not None and mat.shape[0] >= 2:
        # Ultralytics layout: rows = predicted, cols = true; last index = background
        tp, fp, fn = int(mat[0, 0]), int(mat[0, -1]), int(mat[-1, 0])
        pc, rc2 = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        row.update({f"TP@{cm_conf}": tp, f"FP@{cm_conf}": fp, f"FN@{cm_conf}": fn,
                    f"P@{cm_conf} %": pct(pc), f"R@{cm_conf} %": pct(rc2),
                    f"F1@{cm_conf} %": pct(2 * pc * rc2 / max(pc + rc2, 1e-9))})
    speed = getattr(r, "speed", {}) or {}
    row["Inference ms/img"] = round(float(speed.get("inference", np.nan)), 2)
    return row, mat


def plot_confusion(mats, cm_conf=0.25):
    n = len(mats)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4))
    axes = np.atleast_1d(axes)
    for ax, (run, mat) in zip(axes, mats.items()):
        tp, fp, fn = mat[0, 0], mat[0, -1], mat[-1, 0]
        grid = np.array([[tp, fp], [fn, 0]], dtype=float)                # rows: pred vehicle / bg
        tot_true = tp + fn                                               # all GT vehicles
        ax.imshow(grid / max(grid.max(), 1), cmap="Blues", vmin=0, vmax=1)
        cells = [[f"TP\n{int(tp):,}\n({100*tp/max(tot_true,1):.1f}% of GT)", f"FP\n{int(fp):,}"],
                 [f"FN\n{int(fn):,}\n({100*fn/max(tot_true,1):.1f}% of GT)", "TN\n(not defined)"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cells[i][j], ha="center", va="center", fontsize=9,
                        color="white" if grid[i, j] > 0.5 * grid.max() else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["vehicle", "background"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["vehicle", "background"])
        ax.set_xlabel("True"); ax.set_ylabel("Predicted")
        ax.set_title(label(*SUB[run]), fontsize=10)
    fig.suptitle(f"Confusion matrices (val, best.pt, confidence >= {cm_conf})")
    plt.tight_layout(); plt.savefig(OUT / "06_confusion_matrices.png", dpi=200); plt.close()


# ------------------------------------------------------------------ learning curves
def load_csv(n):
    f = RUNS / n / "results.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df.columns = df.columns.str.strip()
    df["fitness"] = 0.1 * df[M["mAP50"]] + 0.9 * df[M["mAP50-95"]]
    return df


def plot_learning_single(n, df):
    b = df.loc[df.fitness.idxmax()]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, k in zip(axes[0], ("box", "cls", "dfl")):
        ax.plot(df.epoch, df[f"train/{k}_loss"], label="train", lw=1.4)
        ax.plot(df.epoch, df[f"val/{k}_loss"], label="val", lw=1.4)
        ax.axvline(b.epoch, ls="--", c="k", lw=.8)
        ax.set_title(f"{k} loss"); ax.legend(fontsize=8)
    for ax, (ttl, ks) in zip(axes[1], (("Precision / Recall", ("P", "R")), ("mAP50", ("mAP50",)),
                                       ("mAP50-95", ("mAP50-95",)))):
        for k in ks:
            ax.plot(df.epoch, df[M[k]], lw=1.4, label=k)
        ax.axvline(b.epoch, ls="--", c="k", lw=.8, label=f"best epoch {int(b.epoch)}")
        ax.set_title(ttl); ax.legend(fontsize=8)
    for ax in axes.ravel():
        ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    fig.suptitle(f"Learning curves – {label(*SUB[n])}")
    plt.tight_layout(); plt.savefig(OUT / f"{n}_learning_curves.png", dpi=200); plt.close()


def plot_learning_all(dfs):
    cols = [("train/box_loss", "train box loss"), ("val/box_loss", "val box loss"),
            ("train/cls_loss", "train cls loss"), ("val/cls_loss", "val cls loss"),
            (M["mAP50"], "val mAP50"), (M["mAP50-95"], "val mAP50-95")]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    for ax, (c, t) in zip(axes.ravel(), cols):
        for n, df in dfs.items():
            ax.plot(df.epoch, df[c], lw=1.2, color=COLORS[n], label=label(*SUB[n]))
        ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Learning curves – YOLOv8-n on M3OT (4 subsets)")
    plt.tight_layout(); plt.savefig(OUT / "06_learning_curves.png", dpi=200); plt.close()


def to_md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


SUB = {name(d, m): (d, m) for d, m in SUBSETS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help='"cpu" (default, safe during training) or 0 for GPU')
    ap.add_argument("--conf", type=float, default=0.001, help="val confidence threshold (Ultralytics default)")
    ap.add_argument("--cm-conf", type=float, default=0.25, help="confidence threshold for the confusion matrix")
    ap.add_argument("--subsets", nargs="+", default=list(SUB))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # learning curves (only need results.csv)
    dfs = {n: df for n in a.subsets if (df := load_csv(n)) is not None}
    for n, df in dfs.items():
        plot_learning_single(n, df)
    if dfs:
        plot_learning_all(dfs)

    # scores + confusion matrices (need best.pt)
    rows, mats = [], {}
    for n in a.subsets:
        if not (RUNS / n / "weights" / "best.pt").exists():
            print(f"[skip] {n}: no best.pt"); continue
        print(f"validating {n} on {a.device} ...")
        row, mat = evaluate(n, a.device, a.conf, a.cm_conf)
        rows.append(row)
        if mat is not None:
            mats[n] = mat
    if rows:
        s = pd.DataFrame(rows)
        s.to_csv(OUT / "06_detection_scores.csv", index=False)
        (OUT / "06_detection_scores.md").write_text(to_md(s.drop(columns=["run"])), encoding="utf-8")
        pd.set_option("display.width", 250, "display.max_columns", 30)
        print("\n================ DETECTION SCORES (val, best.pt) ================")
        print(s.drop(columns=["run"]).to_string(index=False))
    if mats:
        plot_confusion(mats, a.cm_conf)
    print(f"\nSaved to {OUT}")
    print("  06_detection_scores.csv/.md, 06_confusion_matrices.png, 06_learning_curves.png, <subset>_learning_curves.png")


if __name__ == "__main__":
    main()
