"""Train & export lightweight 4-corner fretboard keypoint TorchScript model (fretboard_kp4.pt).

Input tensor  : (B, 6, 96, 256) float32
    ch 0: normalized grayscale [0, 1]
    ch 1: normalized |Sobel_y| (horizontal string edges)
    ch 2: normalized |Sobel_x| (vertical fretwire edges)
    ch 3: CLIPSeg neck probability [0, 1]
    ch 4: CLIPSeg headstock probability [0, 1]
    ch 5: CLIPSeg body probability [0, 1]

Output tensor : (B, 5, 48, 128) logits
    ch 0..3: corner heatmaps [nut_top, ref12_top, ref12_bot, nut_bot]
    ch 4   : tight fretboard neck interior mask
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent.parent / "backend" / "models"
OUT_PATH = OUT_DIR / "fretboard_kp4.pt"

IN_W, IN_H = 256, 96
OUT_W, OUT_H = 128, 48


def _conv_bn_relu(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class FretboardCornerKeypointNet(nn.Module):
    """Compact ~420K-param U-Net Lite for 4-corner fretboard localization."""

    def __init__(self, in_ch: int = 6, out_ch: int = 5) -> None:
        super().__init__()
        self.enc1 = _conv_bn_relu(in_ch, 24)
        self.enc2 = _conv_bn_relu(24, 48)
        self.enc3 = _conv_bn_relu(48, 72)
        self.bot = nn.Sequential(
            nn.Conv2d(72, 112, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True),
            nn.Conv2d(112, 112, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True),
            nn.Conv2d(112, 112, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True),
        )

        self.dec3 = _conv_bn_relu(112 + 72, 64)
        self.dec2 = _conv_bn_relu(64 + 48, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32 + 24, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        p1 = F.max_pool2d(e1, 2)
        e2 = self.enc2(p1)
        p2 = F.max_pool2d(e2, 2)
        e3 = self.enc3(p2)
        p3 = F.max_pool2d(e3, 2)

        b = self.bot(p3)

        u3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        # Output at half resolution (48x128) = e2 resolution, fuse downsampled e1 for sharp edges
        e1_d = F.avg_pool2d(e1, 2)
        return self.head(torch.cat([d2, e1_d], dim=1))


def _twelve_tet(fret: float) -> float:
    return (1.0 - (2.0 ** (-fret / 12.0))) / 0.5


def _make_gaussian(w: int, h: int, cx: float, cy: float, sigma: float = 2.6) -> np.ndarray:
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))


def _synth_sample(rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one domain-randomized 256x96 guitar strip (6-ch input, 5-ch target, valid_mask)."""
    bg_val = int(rng.integers(15, 195))
    img = np.full((IN_H, IN_W), bg_val, dtype=np.uint8)

    # Background clutter lines / rectangles (wall molding, blinds, shirt stripes)
    for _ in range(int(rng.integers(0, 6))):
        x0 = int(rng.integers(0, IN_W))
        y0 = int(rng.integers(0, IN_H))
        x1 = int(np.clip(x0 + rng.integers(-60, 60), 0, IN_W - 1))
        y1 = int(np.clip(y0 + rng.integers(-35, 35), 0, IN_H - 1))
        cv2.line(img, (x0, y0), (x1, y1), int(rng.integers(20, 235)), int(rng.integers(1, 3)))

    nut_on_right = bool(rng.random() < 0.55)
    # Place nut and 12F inside strip with moderate jitter
    span12 = float(rng.uniform(118.0, 212.0))
    if nut_on_right:
        nut_x = float(rng.uniform(span12 + 12.0, IN_W - 12.0))
        ref12_x = nut_x - span12
    else:
        nut_x = float(rng.uniform(12.0, IN_W - span12 - 12.0))
        ref12_x = nut_x + span12

    cy = float(rng.uniform(IN_H * 0.38, IN_H * 0.62))
    ang_rad = float(np.radians(rng.uniform(-9.0, 9.0)))
    h_nut = float(rng.uniform(18.0, 36.0))
    taper = float(rng.uniform(0.92, 1.24))
    h_12 = h_nut * taper

    dir_x = -math.cos(ang_rad) if nut_on_right else math.cos(ang_rad)
    dir_y = -math.sin(ang_rad) if nut_on_right else math.sin(ang_rad)
    perp_x = -dir_y
    perp_y = dir_x
    if perp_y < 0:
        perp_x, perp_y = -perp_x, -perp_y

    def pt_uv(u: float, v: float) -> Tuple[float, float]:
        hx = nut_x + dir_x * (u * span12)
        hy = cy + dir_y * (u * span12)
        hh = 0.5 * (h_nut + (h_12 - h_nut) * u)
        off = (2.0 * v - 1.0) * hh
        return hx + perp_x * off, hy + perp_y * off

    p_nut_t = pt_uv(0.0, 0.0)
    p_12_t = pt_uv(1.0, 0.0)
    p_12_b = pt_uv(1.0, 1.0)
    p_nut_b = pt_uv(0.0, 1.0)

    # Full fretboard polygon up to fret ~19 (u ~ 1.33)
    max_u = float(rng.uniform(1.18, 1.48))
    p_end_t = pt_uv(max_u, 0.0)
    p_end_b = pt_uv(max_u, 1.0)
    neck_poly = np.array([p_nut_t, p_end_t, p_end_b, p_nut_b], dtype=np.int32)

    # Guitar body silhouette on body end
    body_c = pt_uv(max_u + 0.14, 0.5)
    body_col = int(rng.integers(30, 175))
    cv2.ellipse(img, (int(body_c[0]), int(body_c[1])), (46, 38), float(np.degrees(ang_rad)), 0, 360, body_col, -1)
    # Dark soundhole
    if rng.random() < 0.7:
        sh_c = pt_uv(max_u + 0.08, 0.5)
        cv2.circle(img, (int(sh_c[0]), int(sh_c[1])), int(rng.uniform(12, 20)), int(rng.integers(5, 28)), -1)

    # Headstock silhouette on nut end
    head_c = pt_uv(-0.18, 0.5)
    head_col = int(rng.integers(25, 165))
    cv2.ellipse(img, (int(head_c[0]), int(head_c[1])), (28, int(h_nut * 0.72)), float(np.degrees(ang_rad)), 0, 360, head_col, -1)

    # Fretboard wood tone (ebony/rosewood or maple!)
    is_maple = bool(rng.random() < 0.25)
    fb_col = int(rng.integers(145, 210)) if is_maple else int(rng.integers(22, 88))
    cv2.fillConvexPoly(img, neck_poly, fb_col)

    # Nut line (high contrast bone nut or subtle dark nut)
    nut_col = int(rng.integers(195, 250)) if not is_maple else int(rng.integers(110, 180))
    cv2.line(img, (int(p_nut_t[0]), int(p_nut_t[1])), (int(p_nut_b[0]), int(p_nut_b[1])), nut_col, int(rng.integers(2, 4)))

    # 12-TET fretwires
    wire_col = int(rng.integers(155, 240)) if not is_maple else int(rng.integers(75, 130))
    for f in range(1, 20):
        u = _twelve_tet(float(f))
        if u > max_u:
            break
        if rng.random() < 0.08:
            continue
        pa = pt_uv(u, 0.03)
        pb = pt_uv(u, 0.97)
        lw = 2 if f in (0, 12) and rng.random() < 0.35 else 1
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), wire_col, lw)

    # Fretboard dot inlays (3, 5, 7, 9, 12 double, 15, 17)
    if rng.random() < 0.75:
        inlay_col = int(rng.integers(175, 245)) if not is_maple else int(rng.integers(25, 70))
        for f in (3, 5, 7, 9, 15, 17):
            u_m = 0.5 * (_twelve_tet(f - 1) + _twelve_tet(f))
            if u_m < max_u:
                pm = pt_uv(u_m, 0.5)
                cv2.circle(img, (int(pm[0]), int(pm[1])), 2, inlay_col, -1)
        u12m = 0.5 * (_twelve_tet(11) + _twelve_tet(12))
        for vv in (0.30, 0.70):
            pm = pt_uv(u12m, vv)
            cv2.circle(img, (int(pm[0]), int(pm[1])), 2, inlay_col, -1)

    # 6 strings
    str_col = int(rng.integers(145, 235)) if not is_maple else int(rng.integers(60, 125))
    for s in range(6):
        vv = 0.08 + 0.84 * (s / 5.0)
        pa = pt_uv(-0.04, vv)
        pb = pt_uv(max_u + 0.08, vv)
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), str_col, 1)

    # Simulated fretting hand occlusion blob
    if rng.random() < 0.88:
        u_h = float(rng.uniform(0.06, 1.15))
        hc = pt_uv(u_h, float(rng.uniform(0.42, 0.92)))
        hand_col = int(rng.integers(115, 225))
        cv2.ellipse(
            img,
            (int(hc[0]), int(hc[1])),
            (int(rng.uniform(10, 22)), int(rng.uniform(14, 28))),
            float(rng.uniform(-25, 25)),
            0,
            360,
            hand_col,
            -1,
        )

    # Blur + noise + random contrast
    if rng.random() < 0.55:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    alpha = float(rng.uniform(0.75, 1.25))
    beta = float(rng.uniform(-20.0, 20.0))
    noise = rng.normal(0.0, float(rng.uniform(2.0, 12.0)), img.shape)
    img = np.clip(img.astype(np.float32) * alpha + beta + noise, 0, 255).astype(np.uint8)

    # Channels 0..2: gray & Sobel edges
    gray_f = img.astype(np.float32) / 255.0
    soby = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
    sobx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
    soby = soby / max(1e-4, float(np.percentile(soby, 99.0)))
    sobx = sobx / max(1e-4, float(np.percentile(sobx, 99.0)))
    soby = np.clip(soby, 0.0, 1.0)
    sobx = np.clip(sobx, 0.0, 1.0)

    # Channels 3..5: simulated noisy CLIPSeg probability maps (with occasional dropout)
    p_neck = np.zeros((IN_H, IN_W), dtype=np.float32)
    p_head = np.zeros((IN_H, IN_W), dtype=np.float32)
    p_body = np.zeros((IN_H, IN_W), dtype=np.float32)
    if rng.random() < 0.85:
        cv2.fillConvexPoly(p_neck, neck_poly, float(rng.uniform(0.55, 0.95)))
        p_neck = cv2.GaussianBlur(p_neck, (15, 15), 0)
        p_neck = np.clip(p_neck + rng.normal(0, 0.06, p_neck.shape).astype(np.float32), 0.0, 1.0)
    if rng.random() < 0.78:
        cv2.ellipse(p_head, (int(head_c[0]), int(head_c[1])), (32, int(h_nut * 0.9)), 0, 0, 360, float(rng.uniform(0.5, 0.9)), -1)
        p_head = cv2.GaussianBlur(p_head, (17, 17), 0)
    if rng.random() < 0.82:
        cv2.ellipse(p_body, (int(body_c[0]), int(body_c[1])), (52, 42), 0, 0, 360, float(rng.uniform(0.5, 0.92)), -1)
        p_body = cv2.GaussianBlur(p_body, (17, 17), 0)

    x_in = np.stack([gray_f, soby, sobx, p_neck, p_head, p_body], axis=0).astype(np.float32)

    # Targets at 48x128 (0.5x scale)
    sx, sy = OUT_W / float(IN_W), OUT_H / float(IN_H)
    corners = [p_nut_t, p_12_t, p_12_b, p_nut_b]
    target = np.zeros((5, OUT_H, OUT_W), dtype=np.float32)
    valid = np.zeros(4, dtype=np.float32)
    for ci, (cx_p, cy_p) in enumerate(corners):
        if -4.0 <= cx_p <= IN_W + 4.0 and -4.0 <= cy_p <= IN_H + 4.0:
            target[ci] = _make_gaussian(OUT_W, OUT_H, cx_p * sx, cy_p * sy, sigma=2.4)
            valid[ci] = 1.0

    # Tight fretboard mask (nut -> fret 12/14)
    mask_poly = np.array(
        [[pt[0] * sx, pt[1] * sy] for pt in (p_nut_t, p_12_t, p_12_b, p_nut_b)],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(target[4], mask_poly, 1.0)
    return x_in, target, valid


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training FretboardCornerKeypointNet on {device}...")

    rng = np.random.default_rng(42)
    n_train = 4096
    n_val = 256
    X_tr, Y_tr, V_tr = zip(*[_synth_sample(rng) for _ in range(n_train)])
    X_va, Y_va, V_va = zip(*[_synth_sample(rng) for _ in range(n_val)])

    X_tr_t = torch.from_numpy(np.stack(X_tr))
    Y_tr_t = torch.from_numpy(np.stack(Y_tr))
    V_tr_t = torch.from_numpy(np.stack(V_tr))

    X_va_t = torch.from_numpy(np.stack(X_va)).to(device)
    Y_va_t = torch.from_numpy(np.stack(Y_va)).to(device)
    V_va_t = torch.from_numpy(np.stack(V_va)).to(device)

    model = FretboardCornerKeypointNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    steps = 1200
    batch_size = 48
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n_train, (batch_size,))
        xb = X_tr_t[idx].to(device)
        yb = Y_tr_t[idx].to(device)
        vb = V_tr_t[idx].to(device)

        logits = model(xb)
        probs_hm = torch.sigmoid(logits[:, :4])
        w_hm = (1.0 + 28.0 * yb[:, :4]) * vb[:, :, None, None]
        loss_hm = (w_hm * (probs_hm - yb[:, :4]) ** 2).sum() / (w_hm.sum() + 1e-6)
        loss_mask = F.binary_cross_entropy_with_logits(logits[:, 4], yb[:, 4])
        loss = loss_hm * 18.0 + loss_mask

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % 300 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                v_logits = model(X_va_t)
                v_hm = torch.sigmoid(v_logits[:, :4]).cpu().numpy()
                y_hm = Y_va_t[:, :4].cpu().numpy()
                v_m = V_va_t.cpu().numpy()
                errs = []
                for bi in range(n_val):
                    for ci in range(4):
                        if v_m[bi, ci] < 0.5:
                            continue
                        hm = v_hm[bi, ci]
                        py, px = np.unravel_index(np.argmax(hm), (OUT_H, OUT_W))
                        # Subpixel 3x3 weighted centroid around peak
                        y0, y1 = max(0, py - 1), min(OUT_H, py + 2)
                        x0, x1 = max(0, px - 1), min(OUT_W, px + 2)
                        patch = hm[y0:y1, x0:x1]
                        wsum = float(np.sum(patch)) + 1e-8
                        xs_p = np.arange(x0, x1, dtype=np.float32)[None, :]
                        ys_p = np.arange(y0, y1, dtype=np.float32)[:, None]
                        spx = float(np.sum(patch * xs_p) / wsum)
                        spy = float(np.sum(patch * ys_p) / wsum)
                        gy, gx = np.unravel_index(np.argmax(y_hm[bi, ci]), (OUT_H, OUT_W))
                        errs.append(math.hypot((spx - gx) * 2.0, (spy - gy) * 2.0))
                rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else 999.0
                med_e = float(np.median(errs)) if errs else 999.0
            print(f"  step {step:4d}/{steps} | loss={loss.item():.4f} | val_med={med_e:.2f}px | val_rmse={rmse:.2f}px (256x96)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cpu_model = model.cpu().eval()
    scripted = torch.jit.script(cpu_model)
    scripted.save(str(OUT_PATH))
    sz_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Saved TorchScript model: {OUT_PATH} ({sz_kb:.1f} KB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
