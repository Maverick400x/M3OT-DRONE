r"""
Step 12 - Learning curves and confusion matrices for the fusion runs, next to the RGB-only and
IR-only YOLOv8-n baselines (no GPU needed; reads results.csv files and the 08 table).

Figures (per drone, in <WORK>\results\fusion\report\):
  12_learning_curves_d<N>.png   train box/cls/dfl loss + val P, R, F1, mAP50, mAP50-95 per epoch,
                                best epoch of every run marked
  12_confusion_matrices_d<N>.png  vehicle/background matrix per model at conf 0.25 (counts + % of GT)
  12_metrics_bar_d<N>.png       mAP50 / mAP50-95 / F1 per model
  12_curves_<run>.png           one figure per fusion run (all curves of that run)

Run AFTER 08_eval_fusion.py (the confusion matrices use its TP/FP/FN):
  C:\ra3env\Scripts\python.exe 12_fusion_report.py
  C:\ra3env\Scripts\python.exe 12_fusion_report.py --drone 2 --runs d2_c2former_P3-P4_aug2 d2_add_aug2
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import WORK, RUNS, RESULTS

OUT = RESULTS / "fusion" / "report"
# fixed categorical order (colour follows the model, never its rank)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})

COLS = {"box": "train/box_loss", "cls": "train/cls_loss", "dfl": "train/dfl_loss",
        "P": "metrics/precision(B)", "R": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)"}


def read_args(rd):
    d = {}
    f = rd / "args.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                d[k.strip()] = v.strip()
    return d


def load(csv):
    df = pd.read_csv(csv)
    df.columns = df.columns.str.strip()
    p, r = df[COLS["P"]], df[COLS["R"]]
    df["F1"] = 2 * p * r / (p + r).replace(0, np.nan)
    df["fitness"] = 0.1 * df[COLS["mAP50"]] + 0.9 * df[COLS["mAP50-95"]]
    return df


def collect(drone, wanted):
    """-> ordered dict label -> (df, colour). Baselines first so their colours never change."""
    runs = {}
    for mod, lab in (("ir", "YOLOv8-n IR only"), ("rgb", "YOLOv8-n RGB only")):
        f = RUNS / f"d{drone}_{mod}" / "results.csv"
        if f.exists():
            runs[lab] = load(f)
    fr = WORK / "runs_fusion"
    names = wanted or (sorted(p.name for p in fr.iterdir() if (p / "results.csv").exists()) if fr.exists() else [])
    for n in names:
        rd = fr / n
        if not (rd / "results.csv").exists():
            print(f"[skip] {n}: no results.csv"); continue
        if read_args(rd).get("drone", n[1]) != str(drone) or n.startswith("test"):
            continue
        runs[n] = load(rd / "results.csv")
    colours = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(runs)}
    return runs, colours


def legend_top(fig, runs, colours):
    handles = [plt.Line2D([], [], color=colours[k], lw=2) for k in runs]
    fig.legend(handles, list(runs), loc="upper center", ncol=min(len(runs), 3), bbox_to_anchor=(0.5, 1.02))


def curves(drone, runs, colours):
    panels = [("box", "Train box loss"), ("cls", "Train cls loss"), ("dfl", "Train DFL loss"),
              ("P", "Val precision (%)"), ("R", "Val recall (%)"), ("F1", "Val F1 (%)"),
              ("mAP50", "Val mAP50 (%)"), ("mAP50-95", "Val mAP50-95 (%)")]
    fig, axs = plt.subplots(3, 3, figsize=(13, 10))
    axs = axs.ravel()
    for ax, (key, title) in zip(axs, panels):
        col = COLS.get(key, key)
        pct = key not in ("box", "cls", "dfl")
        for k, df in runs.items():
            if col not in df:
                continue
            y = df[col] * (100 if pct else 1)
            ax.plot(df["epoch"], y, color=colours[k], lw=1.5)
            if pct:
                b = df["fitness"].idxmax()
                ax.plot(df["epoch"][b], y[b], "o", ms=7, color=colours[k], mec="white", mew=1.5, zorder=3)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("epoch")
    # last panel: best-epoch summary table
    ax = axs[-1]; ax.axis("off")
    rows = []
    for k, df in runs.items():
        b = df.loc[df["fitness"].idxmax()]
        rows.append([k.replace("YOLOv8-n ", ""), int(b["epoch"]), f"{100*b[COLS['mAP50']]:.2f}",
                     f"{100*b[COLS['mAP50-95']]:.2f}", f"{100*b['F1']:.2f}"])
    t = ax.table(cellText=rows, colLabels=["model", "best ep.", "mAP50", "mAP50-95", "F1"], loc="center",
                 cellLoc="center", colLoc="center",
                 colWidths=[0.46, 0.13, 0.14, 0.16, 0.12])
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.4)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(color=INK, weight="bold")
    ax.set_title("Best epoch (dot on the curves)", loc="left", color=INK, fontsize=10)
    legend_top(fig, runs, colours)
    fig.suptitle(f"Drone {drone} - learning curves (val split)", y=1.06, fontsize=12, color=INK)
    fig.tight_layout()
    f = OUT / f"12_learning_curves_d{drone}.png"; fig.savefig(f); plt.close(fig)
    print("saved", f)


def single_run_curves(name, df, colour):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for key, ls in (("box", "-"), ("cls", "--"), ("dfl", ":")):
        axs[0].plot(df["epoch"], df[COLS[key]], ls, color=colour, lw=1.5, label=f"{key} loss")
    axs[0].set_title("Train losses", loc="left"); axs[0].legend()
    for key, c in (("mAP50", PALETTE[0]), ("mAP50-95", PALETTE[1])):
        axs[1].plot(df["epoch"], 100 * df[COLS[key]], color=c, lw=1.5, label=key)
    axs[1].set_title("Val mAP (%)", loc="left"); axs[1].legend()
    for key, c in (("P", PALETTE[0]), ("R", PALETTE[1]), ("F1", PALETTE[2])):
        axs[2].plot(df["epoch"], 100 * df[COLS.get(key, key)], color=c, lw=1.5, label=key)
    axs[2].set_title("Val precision / recall / F1 (%)", loc="left"); axs[2].legend()
    b = df.loc[df["fitness"].idxmax()]
    for ax in axs:
        ax.axvline(b["epoch"], color=INK2, lw=0.8, ls="--")
        ax.set_xlabel("epoch")
    fig.suptitle(f"{name} - best epoch {int(b['epoch'])} (dashed)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    f = OUT / f"12_curves_{name}.png"; fig.savefig(f); plt.close(fig)
    print("saved", f)


def confusion(drone, colours):
    f = RESULTS / "fusion" / "08_fusion_detection.csv"
    if not f.exists():
        print("[!] run 08_eval_fusion.py first - confusion matrices skipped"); return None
    t = pd.read_csv(f)
    t = t[(t["Drone"] == f"Drone {drone}") & t["TP@0.25"].notna()]
    if t.empty:
        print(f"[!] no TP/FP/FN for drone {drone} in {f.name}"); return None
    n = len(t)
    fig, axs = plt.subplots(1, n, figsize=(3.4 * n, 3.6), squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#84b9f3", "#1757ac"])
    for ax, (_, r) in zip(axs[0], t.iterrows()):
        tp, fp, fn = int(r["TP@0.25"]), int(r["FP@0.25"]), int(r["FN@0.25"])
        gt = tp + fn
        # rows = predicted, cols = true (Ultralytics layout); background/background is undefined
        frac = np.array([[tp / gt, fp / (tp + fp)], [fn / gt, np.nan]])   # FP shaded by share of predictions
        ax.imshow(np.nan_to_num(frac, nan=0), cmap=cmap, vmin=0, vmax=1)
        txt = [[f"TP\n{tp:,}\n{100*tp/gt:.1f}% of GT", f"FP\n{fp:,}\n{100*fp/(tp+fp):.1f}% of pred."],
               [f"FN\n{fn:,}\n{100*fn/gt:.1f}% of GT", "–"]]
        for i in range(2):
            for j in range(2):
                v = frac[i, j]
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=8.5,
                        color="white" if (not np.isnan(v) and v > 0.55) else INK)
        ax.set_xticks([0, 1], ["vehicle", "background"]); ax.set_yticks([0, 1], ["vehicle", "background"])
        ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        title = str(r["Model"]).replace(" (baseline)", "")
        ax.set_title(title if len(title) < 34 else title[:32] + "…", fontsize=9, color=INK)
    fig.suptitle(f"Drone {drone} - confusion matrices (val, conf ≥ 0.25, IoU 0.45)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout()
    out = OUT / f"12_confusion_matrices_d{drone}.png"; fig.savefig(out); plt.close(fig)
    print("saved", out)
    return t


def bars(drone, t):
    if t is None:
        return
    metrics = ["mAP50 %", "mAP50-95 %", "F1 %"]
    labels = [str(m).replace(" (baseline)", "") for m in t["Model"]]
    x = np.arange(len(t)); w = 0.26
    fig, ax = plt.subplots(figsize=(max(6, 1.9 * len(t)), 3.8))
    for i, m in enumerate(metrics):
        v = t[m].to_numpy(float)
        bs = ax.bar(x + (i - 1) * w, v, w - 0.02, color=PALETTE[i], label=m.replace(" %", ""))
        for b, val in zip(bs, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [l if len(l) < 22 else l[:20] + "…" for l in labels], fontsize=8)
    ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.set_title(f"Drone {drone} - detection scores (val)", loc="left", pad=28)
    fig.tight_layout()
    out = OUT / f"12_metrics_bar_d{drone}.png"; fig.savefig(out); plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone", nargs="+", default=["1", "2"])
    ap.add_argument("--runs", nargs="*", default=None, help="fusion run names (default: all)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for d in a.drone:
        runs, colours = collect(d, a.runs)
        fusion = [k for k in runs if not k.startswith("YOLOv8")]
        if not fusion:
            print(f"Drone {d}: no fusion runs yet - skipped"); continue
        print(f"Drone {d}: {', '.join(runs)}")
        curves(d, runs, colours)
        for k in fusion:
            single_run_curves(k, runs[k], colours[k])
        bars(d, confusion(d, colours))
    print("All figures in", OUT)


if __name__ == "__main__":
    main()
