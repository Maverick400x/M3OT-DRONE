"""
Shared helpers for the RGB-IR fusion experiments (07/08/09):
  * COCO-style AP (mAP50, mAP75, mAP50-95), P/R at the max-F1 confidence (as Ultralytics reports)
  * TP/FP/FN at a fixed confidence (confusion matrix, IoU 0.45)
  * evaluate(model, dataset)  and  detect_pair(model, rgb, ir)
"""
import numpy as np

IOUV = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    """a (N,4), b (M,4) xyxy -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


def match_tp(pred, gt, iouv=IOUV, conf=None):
    """Ultralytics DetectionValidator.match_predictions (identical algorithm).
    pred (N,4) must be in descending-confidence order (NMS output is); pass conf to enforce it.
    Each GT goes to the highest-confidence prediction above the IoU threshold. -> tp (N, len(iouv))"""
    tp = np.zeros((len(pred), len(iouv)), bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    order = np.argsort(-conf, kind="stable") if conf is not None else np.arange(len(pred))
    iou = box_iou(gt, pred[order])                            # (M, N)
    for k, t in enumerate(iouv):
        m = np.array(np.nonzero(iou >= t)).T                   # (gt_idx, pred_idx)
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]  # one GT per prediction (highest IoU)
                m = m[np.unique(m[:, 0], return_index=True)[1]]  # one prediction per GT (highest conf)
            tp[order[m[:, 1].astype(int)], k] = True
    return tp


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(np.interp(x, mrec, mpre), x))


def summarize(tp, conf, n_gt):
    """tp (N,10), conf (N,) over the whole set -> metrics dict.
    Uses Ultralytics' ap_per_class (identical to its val) when available, else the numpy copy below."""
    out = dict(P=0.0, R=0.0, F1=0.0, mAP50=0.0, mAP75=0.0, mAP50_95=0.0, n_gt=int(n_gt), n_pred=len(conf))
    if len(conf) == 0 or n_gt == 0:
        return out
    try:
        from ultralytics.utils.metrics import ap_per_class
        r = ap_per_class(tp.astype(bool), conf.astype(np.float32), np.zeros(len(conf)), np.zeros(int(n_gt)),
                         plot=False)
        p, rc, f1, ap = r[2], r[3], r[4], r[5]
        out.update(P=float(p[0]), R=float(rc[0]), F1=float(f1[0]), mAP50=float(ap[0, 0]),
                   mAP75=float(ap[0, 5]), mAP50_95=float(ap[0].mean()), engine="ultralytics")
        return out
    except Exception:
        out["engine"] = "numpy"
    i = np.argsort(-conf)
    tp, conf = tp[i], conf[i]
    tpc, fpc = tp.cumsum(0), (1 - tp).cumsum(0)
    recall = tpc / (n_gt + 1e-16)
    precision = tpc / (tpc + fpc)
    ap = np.array([compute_ap(recall[:, j], precision[:, j]) for j in range(tp.shape[1])])
    px = np.linspace(0, 1, 1000)
    r = np.interp(-px, -conf, recall[:, 0], left=0)
    p = np.interp(-px, -conf, precision[:, 0], left=1)
    f1 = 2 * p * r / (p + r + 1e-16)
    nf = round(len(f1) * 0.1 * 2) // 2 + 1                      # smoothing as in Ultralytics
    f1s = np.convolve(np.concatenate([np.ones(nf // 2) * f1[0], f1, np.ones(nf // 2) * f1[-1]]),
                      np.ones(nf) / nf, mode="valid")
    k = int(f1s.argmax())
    out.update(P=float(p[k]), R=float(r[k]), F1=float(f1[k]), mAP50=float(ap[0]), mAP75=float(ap[5]),
               mAP50_95=float(ap.mean()), best_conf=float(px[k]))
    return out


def confusion_counts(pred, conf, gt, thr=0.25, iou_thr=0.45):
    """Greedy TP/FP/FN at a fixed confidence threshold for one image."""
    keep = conf >= thr
    pred, conf = pred[keep], conf[keep]
    if len(gt) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(gt)
    iou = box_iou(gt, pred)
    tp, used_g, used_p = 0, set(), set()
    for g, p in sorted(zip(*np.where(iou >= iou_thr)), key=lambda t: -iou[t[0], t[1]]):
        if g in used_g or p in used_p:
            continue
        used_g.add(g); used_p.add(p); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def evaluate(model, dataset, device, batch=16, conf=0.001, iou=0.7, cm_conf=0.25, workers=0):
    """Run the fused detector on a (non-augmented) PairedM3OT dataset -> metrics dict."""
    import torch
    from torch.utils.data import DataLoader
    from paired_data import collate
    from c2former_yolo import nms
    model.eval()
    dl = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=collate)
    tps, confs, n_gt, cm = [], [], 0, np.zeros(3, int)
    with torch.no_grad():
        for rgb, ir, _, raw in dl:
            out = nms(model(rgb.to(device), ir.to(device)), conf=conf, iou=iou)
            for det, gt in zip(out, raw):
                det, gt = det.cpu().numpy(), gt.numpy()
                tps.append(match_tp(det[:, :4], gt, conf=det[:, 4]))
                confs.append(det[:, 4])
                n_gt += len(gt)
                cm += np.array(confusion_counts(det[:, :4], det[:, 4], gt, cm_conf))
    m = summarize(np.concatenate(tps) if tps else np.zeros((0, 10), bool),
                  np.concatenate(confs) if confs else np.zeros(0), n_gt)
    m.update(TP=int(cm[0]), FP=int(cm[1]), FN=int(cm[2]))
    m["fitness"] = 0.1 * m["mAP50"] + 0.9 * m["mAP50_95"]
    return m


def detect_pair(model, rgb, ir, device, conf=0.1, iou=0.7):
    """rgb, ir: HxWx3 uint8 (RGB order) -> (N,6) [x1,y1,x2,y2,conf,cls] float32."""
    import torch
    from c2former_yolo import nms
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].float().div(255).to(device)
    with torch.no_grad():
        det = nms(model(t(rgb), t(ir)), conf=conf, iou=iou)[0]
    return det[:, :6].cpu().numpy().astype(np.float32)
