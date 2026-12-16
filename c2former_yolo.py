"""
Two-stream RGB-IR YOLOv8 with C2Former fusion (adapted to horizontal boxes / tiny objects).

C2Former: M. Yuan, X. Wei, "Calibrated and Complementary Transformer for RGB-Infrared Object
Detection", IEEE TGRS 62, 2024.  Components re-implemented here:
  * AFS  - Adaptive Feature Sampling: predicts an RGB->IR offset (deformable-style) and samples
           both feature maps on a stride-s grid (IR grid shifted by the offset).
  * ICA  - Inter-modality Cross-Attention with Modality Normalization; the output of each
           modality is ADDED TO THE OPPOSITE STREAM (as in the paper).
Differences from the paper (our adaptation for M3OT):
  * YOLOv8 (anchor-free, horizontal boxes) instead of S2A-Net / Cascade R-CNN.
  * Offset limited to +-max_shift feature cells (M3OT RGB-IR offset is ~5-8 px).
  * Output convs are zero-initialised -> training starts from a plain two-stream "add" model.
  * fuse_at can include layer 2 (P2, stride 4) for tiny objects.

YOLOv8 backbone layer indices: 2 = P2 (stride 4), 4 = P3 (8), 6 = P4 (16), 9 = P5 (32).
Paper places C2Former at backbone stages 2+3 -> here layers 4 and 6 (default).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_BACKBONE = 10        # layers 0..9 of yolov8*.yaml are the backbone


# --------------------------------------------------------------------------- modules
class ModalityNorm(nn.Module):
    """Instance-normalise x, then re-inject mean/std predicted from the other modality."""

    def __init__(self, c):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(c, affine=False)
        self.wd = nn.Conv2d(c, c, 3, padding=1)
        self.wg = nn.Conv2d(c, c, 3, padding=1)
        self.wb = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, other):
        mu = other.mean(dim=(2, 3), keepdim=True)
        sd = other.std(dim=(2, 3), keepdim=True) + 1e-5
        h = F.relu(self.wd(other))
        gamma = self.wg(h) + sd
        beta = self.wb(h) + mu
        return self.inorm(x) * gamma + beta


class AFS(nn.Module):
    """Adaptive Feature Sampling: coarse RGB->IR offset + stride-s sampling of both maps."""

    def __init__(self, c, stride=3, max_shift=2.0):
        super().__init__()
        self.s, self.max_shift = stride, max_shift
        self.reduce = nn.Conv2d(2 * c, c, 1)
        self.dev = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(c // 2, 2, 3, padding=1))
        nn.init.zeros_(self.dev[-1].weight)
        nn.init.zeros_(self.dev[-1].bias)

    def forward(self, xr, xi):
        B, C, H, W = xr.shape
        hs, ws = max(H // self.s, 1), max(W // self.s, 1)
        xd = F.adaptive_avg_pool2d(self.reduce(torch.cat([xr, xi], 1)), (hs, ws))
        dp = self.max_shift * torch.tanh(self.dev(xd))                     # (B,2,hs,ws) in feature cells
        ys = torch.linspace(-1 + 1 / hs, 1 - 1 / hs, hs, device=xr.device, dtype=xr.dtype)
        xs = torch.linspace(-1 + 1 / ws, 1 - 1 / ws, ws, device=xr.device, dtype=xr.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([gx, gy], -1).unsqueeze(0).expand(B, -1, -1, -1)  # (B,hs,ws,2)
        shift = torch.stack([dp[:, 0] * 2 / W, dp[:, 1] * 2 / H], -1)       # cells -> normalised
        sr = F.grid_sample(xr, base, mode="bilinear", align_corners=False)
        si = F.grid_sample(xi, base + shift, mode="bilinear", align_corners=False)
        return sr, si, dp


class C2FormerBlock(nn.Module):
    """AFS + ICA. Returns (delta_for_rgb_stream, delta_for_ir_stream)."""

    def __init__(self, c, afs_stride=3, max_shift=2.0):
        super().__init__()
        d = max(c // 2, 16)
        self.d = d
        self.afs = AFS(c, afs_stride, max_shift)
        self.mn_rgb, self.mn_ir = ModalityNorm(c), ModalityNorm(c)
        self.q_rgb, self.q_ir = nn.Conv2d(c, d, 1), nn.Conv2d(c, d, 1)
        self.k_rgb, self.k_ir = nn.Conv2d(c, d, 1), nn.Conv2d(c, d, 1)
        self.v_rgb, self.v_ir = nn.Conv2d(c, d, 1), nn.Conv2d(c, d, 1)
        self.out_rgb, self.out_ir = nn.Conv2d(d, c, 1), nn.Conv2d(d, c, 1)   # W_m, W_n
        for m in (self.out_rgb, self.out_ir):                               # start as identity
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.last_offset = None

    @staticmethod
    def _tokens(x):
        return x.flatten(2).transpose(1, 2)                                 # (B,N,d)

    def forward(self, xr, xi):
        H, W = xr.shape[-2:]
        sr, si, dp = self.afs(xr, xi)
        self.last_offset = dp.detach()
        hs, ws = sr.shape[-2:]
        nr = self.mn_rgb(sr, si)            # RGB mapped to IR statistics
        ni = self.mn_ir(si, sr)             # IR mapped to RGB statistics
        with torch.autocast(device_type=xr.device.type, enabled=False):
            nr, ni, sr, si = nr.float(), ni.float(), sr.float(), si.float()   # AMP: attention in fp32
            q_r, q_i = self._tokens(self.q_rgb(nr)), self._tokens(self.q_ir(ni))
            k_r, k_i = self._tokens(self.k_rgb(sr)), self._tokens(self.k_ir(si))
            v_r, v_i = self._tokens(self.v_rgb(sr)), self._tokens(self.v_ir(si))
            scale = 1.0 / math.sqrt(self.d)
            m_rgb = torch.softmax(q_i @ k_r.transpose(1, 2) * scale, dim=-1)   # IR queries -> RGB
            m_ir = torch.softmax(q_r @ k_i.transpose(1, 2) * scale, dim=-1)    # RGB queries -> IR
            y_rgb = (m_rgb @ v_r).transpose(1, 2).reshape(-1, self.d, hs, ws)  # RGB info at IR positions
            y_ir = (m_ir @ v_i).transpose(1, 2).reshape(-1, self.d, hs, ws)    # IR info at RGB positions
        y_rgb, y_ir = y_rgb.to(xr.dtype), y_ir.to(xr.dtype)
        to_ir = F.interpolate(self.out_rgb(y_rgb), size=(H, W), mode="bilinear", align_corners=False)
        to_rgb = F.interpolate(self.out_ir(y_ir), size=(H, W), mode="bilinear", align_corners=False)
        return to_rgb, to_ir


# --------------------------------------------------------------------------- model
class TwoStreamYOLO(nn.Module):
    """RGB stream = YOLOv8 backbone, IR stream = copy of it; fused features feed the YOLOv8 neck+head.

    fusion: 'add'      -> plain two-stream baseline (features summed per level)
            'c2former' -> C2Former blocks at the layers in fuse_at, plus summing per level
    """

    def __init__(self, cfg="yolov8n.yaml", pretrained="yolov8n.pt", nc=1, fusion="c2former",
                 fuse_at=(4, 6), afs_stride=3, max_shift=2.0):
        super().__init__()
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import DEFAULT_CFG

        self.det = DetectionModel(cfg, ch=3, nc=nc, verbose=False)
        if pretrained:
            self.det.load(YOLO(pretrained).model)                  # COCO weights (head cls layer skipped)
        self.det.args = get_cfg(DEFAULT_CFG)                       # box/cls/dfl gains for the loss
        self.ir_backbone = copy.deepcopy(self.det.model[:N_BACKBONE])
        self.fusion = fusion
        self.fuse_at = tuple(int(i) for i in fuse_at) if fusion == "c2former" else ()
        self.cfg = dict(cfg=cfg, nc=nc, fusion=fusion, fuse_at=list(self.fuse_at),
                        afs_stride=afs_stride, max_shift=max_shift)

        # channel count of every backbone layer (dummy pass)
        with torch.no_grad():
            x, chans = torch.zeros(1, 3, 64, 64), []
            for i in range(N_BACKBONE):
                x = self.det.model[i](x)
                chans.append(x.shape[1])
        self.fusers = nn.ModuleDict({str(i): C2FormerBlock(chans[i], afs_stride, max_shift)
                                     for i in self.fuse_at})
        self.stride = self.det.stride

    @property
    def head(self):
        return self.det.model[-1]

    def forward(self, rgb, ir):
        y, xr, xi = [], rgb, ir
        for i in range(N_BACKBONE):
            xr = self.det.model[i](xr)
            xi = self.ir_backbone[i](xi)
            if str(i) in self.fusers:
                d_r, d_i = self.fusers[str(i)](xr, xi)
                xr, xi = xr + d_r, xi + d_i                         # add to opposite streams
            y.append(xr + xi)                                       # fused multi-scale feature
        x = y[-1]
        for m in self.det.model[N_BACKBONE:]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x)
        return x            # train: list of 3 maps; eval: (pred, maps) or pred


def build_loss(model):
    """YOLOv8 detection loss for the shared neck/head (works across Ultralytics versions)."""
    if hasattr(model.det, "init_criterion"):
        return model.det.init_criterion()
    from ultralytics.utils.loss import v8DetectionLoss
    return v8DetectionLoss(model.det)


def _to_vec(x):
    """loss parts -> 1-D float tensor; accepts tensor, list/tuple or dict (Ultralytics >= 8.4)."""
    if isinstance(x, dict):
        vals = [v for v in x.values() if torch.is_tensor(v) or isinstance(v, (int, float))]
        return torch.stack([torch.as_tensor(v, dtype=torch.float32).reshape(()) if not torch.is_tensor(v)
                            else v.float().sum() for v in vals]) if vals else torch.zeros(3)
    if isinstance(x, (list, tuple)):
        return torch.stack([torch.as_tensor(v).float().sum() for v in x])
    return x.float().reshape(-1)


def compute_loss(criterion, preds, batch):
    out = criterion(preds, batch)
    if isinstance(out, dict):                           # loss returned as a dict only
        items = _to_vec(out).detach()
        total = sum(v.sum() for v in out.values() if torch.is_tensor(v) and v.requires_grad)
        return total, torch.cat([items, torch.zeros(3)])[:3]
    total, items = out[0], out[1]
    total = _to_vec(total).sum() if not torch.is_tensor(total) else total.sum()
    items = _to_vec(items).detach().cpu()
    return total, torch.cat([items, torch.zeros(3)])[:3]


def nms(preds, conf=0.001, iou=0.7, max_det=300):
    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    if isinstance(preds, dict):                          # Ultralytics >= 8.4 head output
        preds = next(v for v in preds.values() if torch.is_tensor(v) and v.ndim == 3)
    return non_max_suppression(preds, conf_thres=conf, iou_thres=iou, max_det=max_det)


def save_checkpoint(model, path, extra=None):
    torch.save({"cfg": model.cfg, "state_dict": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["cfg"]
    model = TwoStreamYOLO(cfg=c["cfg"], pretrained=None, nc=c["nc"], fusion=c["fusion"],
                          fuse_at=c["fuse_at"], afs_stride=c["afs_stride"], max_shift=c["max_shift"])
    _match_head(model, ck["state_dict"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def _match_head(model, sd):
    """Rebuild the head's classification branches (cv3) with the channel sizes stored in the checkpoint.
    Ultralytics may build cv3 with a different hidden width (e.g. 80 when COCO weights were loaded at
    training time, 64 for a fresh nc=1 model), which makes load_state_dict fail."""
    from ultralytics.nn.modules.conv import Conv
    head = model.det.model[-1]
    pre = None
    for k in sd:
        if k.endswith(".cv3.0.0.conv.weight") and k.startswith("det.model."):
            pre = k[: -len("0.0.conv.weight")]                    # e.g. 'det.model.22.cv3.'
            break
    if pre is None:
        return
    for i in range(len(head.cv3)):
        w0, w2 = sd.get(f"{pre}{i}.0.conv.weight"), sd.get(f"{pre}{i}.2.weight")
        if w0 is None or w2 is None:
            continue
        c3, cin, nc = w0.shape[0], w0.shape[1], w2.shape[0]
        cur = head.cv3[i][0].conv.weight.shape if hasattr(head.cv3[i][0], "conv") else None
        if cur is not None and tuple(cur[:2]) == (c3, cin):
            continue
        head.cv3[i] = nn.Sequential(Conv(cin, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, nc, 1))
