r"""
Step 7 - Train a two-stream RGB-IR YOLOv8-n with C2Former fusion on one M3OT drone.

Same training recipe as the single-modality baseline (Adam, lr 1e-3, wd 5e-4, momentum 0.937,
300 epochs, patience 100, warm-up 3 epochs, linear LR decay to 0.01x, EMA, AMP), batch 16 (6 GB GPU).
Paired mosaic + flips are applied identically to RGB and IR; mosaic is switched off for the last 10 epochs.

Examples (run from E:\code files with C:\ra3env\Scripts\python.exe):
  07_train_fusion.py --drone 1 --fusion add                        # plain two-stream (sum) baseline
  07_train_fusion.py --drone 1 --fusion c2former --fuse-at 4 6     # C2Former at P3+P4 (paper's stages 2+3)
  07_train_fusion.py --drone 1 --fusion c2former --fuse-at 2 4     # tiny-object variant (P2+P3)
  07_train_fusion.py --drone 1 --fusion c2former --epochs 3        # quick smoke test
Outputs: <WORK>\runs_fusion\<name>\  best.pt, last.pt, results.csv, args.txt
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import WORK, IMGSZ
from paired_data import PairedM3OT, collate
from c2former_yolo import TwoStreamYOLO, build_loss, compute_loss, save_checkpoint
from fusion_utils import evaluate


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone", default="1", choices=["1", "2"])
    ap.add_argument("--fusion", default="c2former", choices=["add", "c2former"])
    ap.add_argument("--fuse-at", type=int, nargs="+", default=[4, 6], help="backbone layers: 2=P2, 4=P3, 6=P4")
    ap.add_argument("--afs-stride", type=int, default=3)
    ap.add_argument("--max-shift", type=float, default=2.0, help="max AFS offset in feature cells")
    ap.add_argument("--label-mod", default="ir", choices=["ir", "rgb"], help="whose gt.txt is the target")
    ap.add_argument("--ir-shift", type=int, default=0, help="pair RGB frame f with IR frame f+shift")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--aug", default="ultra", choices=["ultra", "basic"],
                    help="ultra = Ultralytics-style scale/translate/HSV (default); basic = first version")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--translate", type=float, default=0.1)
    ap.add_argument("--degrees", type=float, default=0.0)
    ap.add_argument("--flipud", type=float, default=0.0, help="Ultralytics default 0 (baseline used 0)")
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--model", default="yolov8n", help="yolov8n / yolov8s ...")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing finished run")
    return ap.parse_args()


def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return torch.optim.Adam([{"params": decay, "weight_decay": wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.937, 0.999))


def main():
    a = parse()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device(f"cuda:{a.device}" if a.device.isdigit() and torch.cuda.is_available() else "cpu")
    tag = a.fusion if a.fusion == "add" else f"c2former_P{'-P'.join(str({2: 2, 4: 3, 6: 4, 9: 5}[i]) for i in a.fuse_at)}"
    name = a.name or f"d{a.drone}_{tag}" + (f"_shift{a.ir_shift}" if a.ir_shift else "") + \
        ("_rgblabels" if a.label_mod == "rgb" else "") + ("_aug2" if a.aug == "ultra" else "")
    out = WORK / "runs_fusion" / name
    if (out / "best.pt").exists() and not a.resume and not a.overwrite:
        raise SystemExit(f"{out} already has a trained model. Use --resume to continue it, "
                         f"--name <new name> for a new run, or --overwrite to replace it.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.txt").write_text("\n".join(f"{k}: {v}" for k, v in vars(a).items()))
    print(f"run: {out}\ndevice: {dev}")

    # ---------------- data
    H, W = 512, 640
    tr = PairedM3OT(a.drone, "train", a.label_mod, augment=True, mosaic=a.mosaic, ir_shift=a.ir_shift, size=(H, W),
                    aug=a.aug, scale=a.scale, translate=a.translate, degrees=a.degrees, flipud=a.flipud)
    print(f"augmentation: {a.aug}" + (f" (scale {a.scale}, translate {a.translate}, flipud {a.flipud}, HSV)"
                                       if a.aug == "ultra" else " (flips + brightness/contrast)"))
    va = PairedM3OT(a.drone, "val", a.label_mod, augment=False, ir_shift=a.ir_shift, size=(H, W))
    print(f"train pairs: {len(tr)} | val pairs: {len(va)}")
    def make_loader():
        return DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                          drop_last=True, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    dl = make_loader()

    # ---------------- model
    model = TwoStreamYOLO(cfg=f"{a.model}.yaml", pretrained=f"{a.model}.pt", nc=1, fusion=a.fusion,
                          fuse_at=a.fuse_at, afs_stride=a.afs_stride, max_shift=a.max_shift).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_par/1e6:.2f} M | fusion={a.fusion} fuse_at={model.fuse_at}")
    crit = build_loss(model)
    opt = make_optimizer(model, a.lr, a.weight_decay)
    try:
        from ultralytics.utils.torch_utils import ModelEMA
        ema = ModelEMA(model)
    except Exception:
        ema = None
        print("[!] ModelEMA not available - training without EMA")
    use_amp = dev.type == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lf = lambda e: (1 - e / a.epochs) * (1.0 - a.lrf) + a.lrf
    nb, nw = len(dl), max(round(a.warmup_epochs * len(dl)), 100)

    start, best_fit, best_ep = 0, -1.0, 0
    log = out / "results.csv"
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
        if ema is not None and "ema" in ck:
            ema.ema.load_state_dict(ck["ema"]); ema.updates = ck.get("ema_updates", 0)
        start, best_fit, best_ep = ck["epoch"] + 1, ck["best_fitness"], ck["best_epoch"]
        print(f"resumed at epoch {start}")
    elif log.exists():
        log.unlink()

    # ---------------- train
    t_start = time.time()
    for ep in range(start, a.epochs):
        model.train()
        if a.epochs > a.close_mosaic and ep >= a.epochs - a.close_mosaic and tr.mosaic > 0:
            tr.mosaic = 0.0
            dl = make_loader()                 # workers hold a copy of the dataset -> rebuild
            print("mosaic closed")
        mloss, t0 = torch.zeros(3), time.time()
        for i, (rgb, ir, tgt, _) in enumerate(dl):
            it = i + nb * ep
            lr_now = a.lr * lf(ep)
            if it <= nw:                                            # warm-up
                lr_now = np.interp(it, [0, nw], [0.0, a.lr * lf(ep)])
            for g in opt.param_groups:
                g["lr"] = lr_now
            rgb, ir = rgb.to(dev, non_blocking=True), ir.to(dev, non_blocking=True)
            tgt = {k: v.to(dev) for k, v in tgt.items()}
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                preds = model(rgb, ir)
            if isinstance(preds, (list, tuple)):
                preds = [p.float() for p in preds]
            elif isinstance(preds, dict):
                preds = {k: (v.float() if torch.is_tensor(v) else
                             [t.float() for t in v] if isinstance(v, (list, tuple)) else v)
                         for k, v in preds.items()}
            loss, items = compute_loss(crit, preds, tgt)
            if not math.isfinite(loss.item()):
                print("[!] non-finite loss, batch skipped"); opt.zero_grad(); continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
            mloss = (mloss * i + items.cpu()) / (i + 1)
            if i % 20 == 0 or i == nb - 1:
                mem = torch.cuda.memory_reserved() / 2**30 if dev.type == "cuda" else 0
                print(f"\repoch {ep+1}/{a.epochs} [{i+1}/{nb}] box {mloss[0]:.3f} cls {mloss[1]:.3f} "
                      f"dfl {mloss[2]:.3f} lr {lr_now:.2e} mem {mem:.1f}G", end="", flush=True)
        # ---------------- validate
        evm = ema.ema if ema is not None else model
        m = evaluate(evm, va, dev, batch=a.batch, workers=0)
        dt = time.time() - t0
        print(f"\n  val: P {m['P']:.3f} R {m['R']:.3f} mAP50 {m['mAP50']:.3f} mAP50-95 {m['mAP50_95']:.3f} "
              f"| {dt:.0f}s")
        row = dict(epoch=ep + 1, time=round(time.time() - t_start, 1),
                   **{"train/box_loss": float(mloss[0]), "train/cls_loss": float(mloss[1]),
                      "train/dfl_loss": float(mloss[2]),
                      "metrics/precision(B)": m["P"], "metrics/recall(B)": m["R"],
                      "metrics/mAP50(B)": m["mAP50"], "metrics/mAP50-95(B)": m["mAP50_95"],
                      "metrics/mAP75(B)": m["mAP75"], "lr": lr_now})
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        extra = dict(epoch=ep, best_fitness=best_fit, best_epoch=best_ep, metrics=m)
        if m["fitness"] > best_fit:
            best_fit, best_ep = m["fitness"], ep + 1
            extra.update(best_fitness=best_fit, best_epoch=best_ep)
            save_checkpoint(evm, out / "best.pt", extra)
            print(f"  new best (epoch {best_ep}) -> best.pt")
        ck = {"cfg": model.cfg, "state_dict": model.state_dict(), "optimizer": opt.state_dict(), **extra}
        if ema is not None:
            ck.update(ema=ema.ema.state_dict(), ema_updates=ema.updates)
        torch.save(ck, out / "last.pt")
        if ep + 1 - best_ep >= a.patience:
            print(f"EarlyStopping: no improvement for {a.patience} epochs. Best epoch {best_ep}.")
            break
    print(f"done in {(time.time() - t_start) / 60:.1f} min | best epoch {best_ep} | weights: {out / 'best.pt'}")


if __name__ == "__main__":            # required on Windows for DataLoader workers
    main()
