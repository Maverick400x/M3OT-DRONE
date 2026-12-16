r"""
Step 5 - Analyse the YOLOv8-n training runs in <WORK>/runs_det (one folder per subset).

Outputs (in <WORK>/results/training_analysis):
  05_detection_summary.csv / .md   best epoch, P, R, F1, detection accuracy, mAP50, mAP50-95 (%)
  05_settings_check.csv            training settings from args.yaml vs the paper
  05_metrics_bar.png               subsets compared (P, R, F1, Acc, mAP50, mAP50-95)
  05_val_curves.png                mAP50 / mAP50-95 / P / R per epoch, all subsets overlaid
  05_loss_curves.png               train and val losses per epoch, all subsets overlaid
  05_rgb_vs_thermal.png            RGB vs Thermal per drone
  <subset>_curves.png              per-subset curves with the best epoch marked
  figures\<subset>_*.png           copies of Ultralytics' PR / F1 / confusion-matrix plots

Detection accuracy = TP / (TP + FP + FN) = 1 / (1/P + 1/R - 1)   (no true negatives in detection)
F1 = 2PR / (P + R);   best epoch = max fitness = 0.1 * mAP50 + 0.9 * mAP50-95 (Ultralytics)

Run:  C:\ra3env\Scripts\python.exe 05_analyze_training.py
"""
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RUNS, RESULTS, SUBSETS, EPOCHS, BATCH, IMGSZ, OPTIM, MODEL, name, label

OUT = RESULTS / "training_analysis"
FIG = OUT / "figures"
COLORS = {"d1_rgb": "#1f77b4", "d1_ir": "#d62728", "d2_rgb": "#2ca02c", "d2_ir": "#ff7f0e"}
M = {"P": "metrics/precision(B)", "R": "metrics/recall(B)",
     "mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)"}
LOSSES = ["train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss", "val/cls_loss", "val/dfl_loss"]
PAPER = dict(model="yolov8n.pt", epochs=EPOCHS, batch=BATCH, imgsz=IMGSZ, **OPTIM)
ULTRA_FIGS = ["results.png", "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png",
              "confusion_matrix.png", "confusion_matrix_normalized.png", "labels.jpg",
              "val_batch0_labels.jpg", "val_batch0_pred.jpg"]


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def det_acc(p, r):
    return 1 / (1 / p + 1 / r - 1) if p > 0 and r > 0 else 0.0


def read_args(run):
    f = run / "args.yaml"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def load_runs():
    runs = {}
    for d, m in SUBSETS:
        n = name(d, m)
        f = RUNS / n / "results.csv"
        if not f.exists():
            print(f"[skip] {n}: no results.csv")
            continue
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        df["fitness"] = 0.1 * df[M["mAP50"]] + 0.9 * df[M["mAP50-95"]]
        runs[n] = dict(df=df, label=label(d, m), drone=d, mod=m, args=read_args(RUNS / n),
                       best_pt=(RUNS / n / "weights" / "best.pt").exists())
    return runs


def summary(runs):
    rows = []
    for n, r in runs.items():
        df = r["df"]
        b = df.loc[df.fitness.idxmax()]
        p, rc = b[M["P"]], b[M["R"]]
        n_ep = int(df.epoch.max())
        ep_max = int(r["args"].get("epochs", EPOCHS))
        patience = int(r["args"].get("patience", 100))
        recent = time.time() - (RUNS / n / "results.csv").stat().st_mtime < 15 * 60
        if n_ep >= ep_max:
            status = "complete (all epochs)"
        elif recent and n_ep - int(b.epoch) < patience:
            status = "RUNNING (still training)"
        elif n_ep - int(b.epoch) >= patience:
            status = "complete (early stop)"
        elif n_ep < 10:
            status = "INCOMPLETE - retrain"
        else:
            status = "running / interrupted"
        rows.append({
            "Subset": r["label"], "run": n, "Status": status, "Epochs run": n_ep,
            "Best epoch": int(b.epoch),
            "Precision %": round(100 * p, 1), "Recall %": round(100 * rc, 1),
            "F1 %": round(100 * f1(p, rc), 1), "Det. accuracy %": round(100 * det_acc(p, rc), 1),
            "mAP50 %": round(100 * b[M["mAP50"]], 1), "mAP50-95 %": round(100 * b[M["mAP50-95"]], 1),
            "Train time (min)": round(df.time.max() / 60, 1) if "time" in df else np.nan,
        })
    return pd.DataFrame(rows)


def settings_check(runs):
    keys = ["model", "epochs", "batch", "imgsz", "optimizer", "lr0", "momentum", "weight_decay",
            "patience", "cache", "workers", "seed"]
    rows = []
    for k in keys:
        row = {"setting": k, "paper": PAPER.get(k, "-")}
        for n, r in runs.items():
            row[n] = r["args"].get(k, "?")
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def plot_bar(s):
    metrics = ["Precision %", "Recall %", "F1 %", "Det. accuracy %", "mAP50 %", "mAP50-95 %"]
    x, w = np.arange(len(metrics)), 0.8 / max(len(s), 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (_, r) in enumerate(s.iterrows()):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + (i - (len(s) - 1) / 2) * w, vals, w, label=r["Subset"], color=COLORS.get(r["run"]))
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 105); ax.set_ylabel("%"); ax.grid(axis="y", alpha=.3)
    ax.set_title("YOLOv8-n detection on M3OT val (best epoch per subset)")
    ax.legend()
    plt.tight_layout(); plt.savefig(OUT / "05_metrics_bar.png", dpi=200); plt.close()


def plot_overlay(runs, cols, fname, title):
    n = len(cols)
    ncols = 2 if n == 4 else 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        for k, r in runs.items():
            df = r["df"]
            if c in df:
                ax.plot(df.epoch, df[c], lw=1.2, color=COLORS.get(k), label=r["label"])
                if c.startswith("metrics"):
                    b = df.loc[df.fitness.idxmax()]
                    ax.scatter(b.epoch, b[c], color=COLORS.get(k), s=30, zorder=3, edgecolor="k")
        ax.set_title(c.replace("metrics/", "").replace("(B)", ""))
        ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(OUT / fname, dpi=200); plt.close()


def plot_single(n, r):
    df = r["df"]
    b = df.loc[df.fitness.idxmax()]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for c, lab in [(M["mAP50"], "mAP50"), (M["mAP50-95"], "mAP50-95"), (M["P"], "Precision"), (M["R"], "Recall")]:
        axes[0].plot(df.epoch, df[c], lw=1.2, label=lab)
    axes[0].axvline(b.epoch, ls="--", c="k", lw=1, label=f"best epoch {int(b.epoch)}")
    axes[0].set_title(f"{r['label']} – val metrics"); axes[0].legend(fontsize=7)
    for c in LOSSES[:3]:
        axes[1].plot(df.epoch, df[c], lw=1.2, label=c.split("/")[1])
    axes[1].set_title("train losses"); axes[1].legend(fontsize=7)
    for c in LOSSES[3:]:
        axes[2].plot(df.epoch, df[c], lw=1.2, label=c.split("/")[1])
    axes[2].axvline(b.epoch, ls="--", c="k", lw=1)
    axes[2].set_title("val losses"); axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / f"{n}_curves.png", dpi=200); plt.close()


def plot_rgb_vs_ir(s):
    metrics = ["Precision %", "Recall %", "F1 %", "mAP50 %", "mAP50-95 %"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, d in zip(axes, ("1", "2")):
        x = np.arange(len(metrics))
        for j, (m, lab) in enumerate((("rgb", "RGB"), ("ir", "Thermal"))):
            q = s[s.run == f"d{d}_{m}"]
            if q.empty:
                continue
            vals = [q.iloc[0][k] for k in metrics]
            bars = ax.bar(x + (j - .5) * .38, vals, .38, label=lab, color=COLORS[f"d{d}_{m}"])
            for bb, v in zip(bars, vals):
                ax.text(bb.get_x() + bb.get_width() / 2, v + .8, f"{v:.1f}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
        ax.set_title(f"Drone {d}: RGB vs Thermal"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.3)
        ax.legend()
    axes[0].set_ylabel("%")
    plt.tight_layout(); plt.savefig(OUT / "05_rgb_vs_thermal.png", dpi=200); plt.close()


def copy_figures(runs):
    FIG.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    for n in runs:
        for f in ULTRA_FIGS:
            src = RUNS / n / f
            if src.exists():
                shutil.copy2(src, FIG / f"{n}_{f}")
                n_copied += 1
    return n_copied


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        raise SystemExit(f"No runs found in {RUNS}")

    s = summary(runs)
    s.to_csv(OUT / "05_detection_summary.csv", index=False)
    (OUT / "05_detection_summary.md").write_text(to_markdown(s.drop(columns=["run"])), encoding="utf-8")
    sc = settings_check(runs)
    sc.to_csv(OUT / "05_settings_check.csv", index=False)

    plot_bar(s)
    plot_overlay(runs, [M["mAP50"], M["mAP50-95"], M["P"], M["R"]], "05_val_curves.png",
                 "Validation metrics per epoch (dot = best epoch)")
    plot_overlay(runs, LOSSES, "05_loss_curves.png", "Train / val losses per epoch")
    plot_rgb_vs_ir(s)
    for n, r in runs.items():
        plot_single(n, r)
    n_fig = copy_figures(runs)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\n================ DETECTION SUMMARY (val, best epoch) ================")
    print(s.drop(columns=["run"]).to_string(index=False))
    print("\n================ SETTINGS vs PAPER ================")
    print(sc.to_string(index=False))
    bad = s[s.Status.str.startswith(("INCOMPLETE", "running", "RUNNING"))]
    if len(bad):
        print("\n[!] Not finished:", ", ".join(bad.run), "- check before running 03_track_boxmot.py")
    print(f"\nSaved tables + plots to {OUT}  ({n_fig} Ultralytics figures copied to {FIG})")


if __name__ == "__main__":
    main()