"""Step 4 - Evaluate tracking results with TrackEval (HOTA, IDF1, MOTA) and compare with the paper's
Table 4 (per drone / modality / tracker, plus 'Overall' = mean of RGB and Thermal) and Table 5 (M3OT row).
Run:  python 04_eval_trackeval.py"""
import numpy as np
import pandas as pd
from config import TRACK_DIR, RESULTS, SUBSETS, TRACKERS, EVAL_SPLIT, name

for alias, typ in (("float", float), ("int", int), ("bool", bool)):     # TrackEval with numpy >= 1.24
    if not hasattr(np, alias):
        setattr(np, alias, typ)
import trackeval

NAMES = {"bytetrack": "ByteTrack", "ocsort": "OC-SORT", "deepocsort": "Deep OC-SORT", "imprassoc": "ImprAsso"}
PAPER_T4 = {  # (UAV, tracker): RGB HOTA, IDF1, MOTA, Thermal HOTA, IDF1, MOTA
    ("Drone 1", "ByteTrack"): (37.7, 59.0, 38.9, 34.9, 62.1, 43.6),
    ("Drone 1", "OC-SORT"): (36.8, 54.3, 34.8, 31.8, 55.3, 35.3),
    ("Drone 1", "Deep OC-SORT"): (31.1, 47.7, 27.8, 31.7, 55.8, 36.2),
    ("Drone 1", "ImprAsso"): (29.6, 40.1, 28.8, 28.2, 43.0, 40.0),
    ("Drone 2", "ByteTrack"): (36.0, 54.8, 36.4, 43.5, 62.8, 51.2),
    ("Drone 2", "OC-SORT"): (33.9, 49.7, 31.8, 37.7, 50.1, 41.9),
    ("Drone 2", "Deep OC-SORT"): (32.1, 47.1, 28.5, 38.3, 54.2, 44.7),
    ("Drone 2", "ImprAsso"): (28.9, 37.1, 29.6, 40.1, 48.3, 48.7)}
PAPER_T5 = {"ByteTrack": (36.9, 56.9, 37.7), "OC-SORT": (35.4, 52.0, 33.3),
            "Deep OC-SORT": (31.6, 47.4, 28.2), "ImprAsso": (29.3, 38.6, 29.2)}


def available_trackers(bench):
    d = TRACK_DIR / "trackers" / f"{bench}-{EVAL_SPLIT}"
    return [t for t in TRACKERS if (d / t / "data").exists() and any((d / t / "data").glob("*.txt"))]


def evaluate(bench):
    trackers = available_trackers(bench)
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=False, PRINT_CONFIG=False, PRINT_RESULTS=False, OUTPUT_SUMMARY=False,
              OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False)
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=str(TRACK_DIR / "gt"), TRACKERS_FOLDER=str(TRACK_DIR / "trackers"), BENCHMARK=bench,
              SPLIT_TO_EVAL=EVAL_SPLIT, TRACKERS_TO_EVAL=trackers, DO_PREPROC=False, PRINT_CONFIG=False)
    res, _ = trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],
                                              [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(),
                                               trackeval.metrics.Identity()])
    out = {}
    for t in trackers:
        r = res["MotChallenge2DBox"][t]["COMBINED_SEQ"]["pedestrian"]
        out[t] = (100 * float(np.mean(r["HOTA"]["HOTA"])), 100 * float(r["Identity"]["IDF1"]),
                  100 * float(r["CLEAR"]["MOTA"]))
    return out


def main():
    rows = []
    for d, m in SUBSETS:
        bench = f"M3OT_{name(d, m)}"
        found = available_trackers(bench)
        if not found:
            print(f"[skip] {bench}: no tracking results"); continue
        missing = [NAMES[t] for t in TRACKERS if t not in found]
        if missing:
            print(f"[note] {bench}: no results for {', '.join(missing)} (shown as NaN)")
        for t, (h, i, mo) in evaluate(bench).items():
            rows.append(dict(UAV=f"Drone {d}", mod="RGB" if m == "rgb" else "Th", tracker=NAMES[t],
                             HOTA=h, IDF1=i, MOTA=mo))
    ours = pd.DataFrame(rows)

    # ---- Table 4
    t4 = []
    for (uav, trk), pv in PAPER_T4.items():
        row = dict(UAV=uav, Tracker=trk)
        for j, (mod, k) in enumerate([(mo, k) for mo in ("RGB", "Th") for k in ("HOTA", "IDF1", "MOTA")]):
            q = ours[(ours.UAV == uav) & (ours.tracker == trk) & (ours["mod"] == mod)]
            row[f"{mod}_{k}"] = round(q[k].iloc[0], 1) if len(q) else np.nan
            row[f"{mod}_{k}_paper"] = pv[j]
        for k in ("HOTA", "IDF1", "MOTA"):
            row[f"All_{k}"] = round((row[f"RGB_{k}"] + row[f"Th_{k}"]) / 2, 1)
            row[f"All_{k}_paper"] = round((row[f"RGB_{k}_paper"] + row[f"Th_{k}_paper"]) / 2, 1)
        t4.append(row)
    t4 = pd.DataFrame(t4)
    for c in [c for c in t4.columns if c.endswith("_paper")]:
        t4[c.replace("_paper", "_diff")] = (t4[c.replace("_paper", "")] - t4[c]).round(1)

    # ---- Table 5 (M3OT row: RGB, mean over the two drones)
    t5 = []
    for trk, pv in PAPER_T5.items():
        q = ours[(ours.tracker == trk) & (ours["mod"] == "RGB")]
        row = dict(Tracker=trk)
        for j, k in enumerate(("HOTA", "IDF1", "MOTA")):
            row[k] = round(q[k].mean(), 1) if len(q) else np.nan
            row[f"{k}_paper"] = pv[j]
            row[f"{k}_diff"] = round(row[k] - pv[j], 1)
        t5.append(row)
    t5 = pd.DataFrame(t5)

    RESULTS.mkdir(parents=True, exist_ok=True)
    t4.to_csv(RESULTS / "04_table4_ours_vs_paper.csv", index=False)
    t5.to_csv(RESULTS / "04_table5_ours_vs_paper.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    for k in ("HOTA", "IDF1", "MOTA"):
        cols = ["UAV", "Tracker"] + [f"{p}_{k}{s}" for p in ("RGB", "Th", "All") for s in ("", "_paper", "_diff")]
        print(f"\n===== Table 4 - {k} (ours | paper | diff) =====")
        print(t4[cols].to_string(index=False))
    print("\n===== Table 5 - M3OT row (RGB, mean of 2 drones) =====")
    print(t5.to_string(index=False))
    print(f"\nMean |diff| over Table 4 (available trackers): "
          f"{t4[[c for c in t4.columns if c.endswith('_diff')]].abs().stack().mean():.2f} points")
    print("Saved to", RESULTS)


if __name__ == "__main__":
    main()
