import sys, time
from ultralytics import YOLO
from config import YOLO_DIR, RUNS, SUBSETS, MODEL, EPOCHS, BATCH, IMGSZ, OPTIM, WORKERS, DEVICE, CACHE, name, label


def main():
    only = set(sys.argv[1:])
    for d, m in SUBSETS:
        n = name(d, m)
        if only and n not in only:
            continue
        if (RUNS / n / "weights" / "best.pt").exists():
            print(f"[skip] {n}: already trained"); continue
        print(f"\n######## {label(d, m)} ########")
        t0 = time.time()
        YOLO(MODEL).train(data=str(YOLO_DIR / n / "data.yaml"), epochs=EPOCHS, batch=BATCH, imgsz=IMGSZ,
                          **OPTIM, device=DEVICE, workers=WORKERS, cache=CACHE, project=str(RUNS), name=n,
                          exist_ok=True, seed=0)
        print(f"{n} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":          # required on Windows
    main()
