"""Prepare the main portrait from the real photo the owner chose (Step 3).

Edits available here, and nothing else: crop to the A2 shape, optional exposure/contrast
(levels), optional background blur behind a classical GrabCut subject mask. Faces are
never touched: the mask is forced to "subject" over every face box, and pixels inside
the mask are copied from the original unchanged.

Usage: python -I portrait.py --num 258 [--blur 0.012] [--levels]
Writes work/portrait/<num>_prepared.png, <num>_mask.jpg and sheets/portrait_<num>_compare.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import mz_common as C  # noqa: E402
from cand_preview import a2_crop_box, font  # noqa: E402

MASK_WORK_EDGE = 1100       # GrabCut runs on a copy this tall
GRABCUT_ITERS = 6
FEATHER_SIGMA = 1.5         # px at mask working size (sets the thin unblurred ring kept around the subject)
LEVELS_CLIP = 0.5           # percentile clipped at each end when --levels is used


def faces_in_crop(photo: dict, box: tuple[int, int, int, int]) -> list[tuple[float, float, float, float]]:
    """Face boxes as fractions (x0, y0, x1, y1) of the crop."""
    w, h = photo["w"], photo["h"]
    cw, ch = box[2] - box[0], box[3] - box[1]
    out = []
    for f in photo["main_faces"]:
        x0, y0 = (f["x"] * w - box[0]) / cw, (f["y"] * h - box[1]) / ch
        out.append((x0, y0, x0 + f["w"] * w / cw, y0 + f["h"] * h / ch))
    return out


def seed_mask(shape: tuple[int, int], faces: list[tuple]) -> np.ndarray:
    """GrabCut seeds: face = sure subject, head + torso = probably subject, rest = probably background."""
    h, w = shape
    m = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    for x0, y0, x1, y1 in faces:
        fw, fh = x1 - x0, y1 - y0
        hx0, hx1 = int(max(0, x0 - 0.15 * fw) * w), int(min(1, x1 + 0.15 * fw) * w)
        hy0, hy1 = int(max(0, y0 - 0.28 * fh) * h), int(min(1, y1 + 0.20 * fh) * h)
        m[hy0:hy1, hx0:hx1] = cv2.GC_PR_FGD
        tx0, tx1 = int(max(0, x0 - 0.45 * fw) * w), int(min(1, x1 + 0.45 * fw) * w)
        m[int(min(1, y1) * h):, tx0:tx1] = cv2.GC_PR_FGD
    for x0, y0, x1, y1 in faces:
        fw, fh = x1 - x0, y1 - y0
        m[int(max(0, y0 + 0.08 * fh) * h):int(min(1, y1 - 0.05 * fh) * h),
          int(max(0, x0 + 0.10 * fw) * w):int(min(1, x1 - 0.10 * fw) * w)] = cv2.GC_FGD
    return m


def keep_only_outer_background(fg: np.ndarray) -> np.ndarray:
    """Background must reach the top, left or right edge of the frame.

    Anything the cut called background that is an island inside the people (a pendant,
    sunglasses, a patch of clothing) or that only touches the bottom edge is subject.
    """
    n, labels = cv2.connectedComponents((fg == 0).astype(np.uint8), connectivity=8)
    edge_labels = set(np.unique(labels[0, :])) | set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    out = np.ones_like(fg)
    for lab in edge_labels:
        if lab == 0:
            continue
        out[labels == lab] = 0
    return out


def subject_mask(rgb: np.ndarray, faces: list[tuple]) -> np.ndarray:
    """Float mask (1 = subject) at full crop size, from classical GrabCut. No ML model."""
    H, W = rgb.shape[:2]
    s = MASK_WORK_EDGE / H
    small = cv2.resize(rgb, (round(W * s), MASK_WORK_EDGE), interpolation=cv2.INTER_AREA)
    m = seed_mask(small.shape[:2], faces)
    bg_share = float((m == cv2.GC_PR_BGD).mean())
    print(f"mask seeds: {bg_share * 100:.1f}% of the frame starts as probable background")
    if bg_share < 0.01:
        raise SystemExit("too little background in this framing to build a mask; run with --blur 0")
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), m, None, bgd, fgd, GRABCUT_ITERS, cv2.GC_INIT_WITH_MASK)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    fg = keep_only_outer_background(fg)
    for x0, y0, x1, y1 in faces:  # faces are subject, whatever the cut decided
        h, w = fg.shape
        fg[int(max(0, y0) * h):int(min(1, y1) * h), int(max(0, x0) * w):int(min(1, x1) * w)] = 1
    hard = cv2.resize(fg, (W, H), interpolation=cv2.INTER_NEAREST)
    for x0, y0, x1, y1 in faces:  # and again at full size, exactly on the face boxes
        hard[int(max(0, y0) * H):int(np.ceil(min(1, y1) * H)), int(max(0, x0) * W):int(np.ceil(min(1, x1) * W))] = 1
    return hard


def blur_background(rgb: np.ndarray, subject: np.ndarray, radius_frac: float) -> np.ndarray:
    """Blur only the background. `subject` is a hard 0/1 mask; its pixels come back byte-identical.

    The soft transition sits wholly outside the subject (the mask is grown first), and the
    blur averages background pixels only, so no skin or hair colour bleeds into it.
    """
    sigma = radius_frac * rgb.shape[1]
    grow = max(3, int(round(FEATHER_SIGMA * 3 * rgb.shape[0] / MASK_WORK_EDGE)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    grown = cv2.dilate(subject, k)
    alpha = np.maximum(cv2.GaussianBlur(grown.astype(np.float32), (0, 0), grow / 3.0), subject.astype(np.float32))
    weight = (1 - grown).astype(np.float32)
    src = rgb.astype(np.float32)
    num = cv2.GaussianBlur(src * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
    blurred = np.where(den > 1e-3, num / np.maximum(den, 1e-3), src)
    a = alpha[..., None]
    out = np.clip(src * a + blurred * (1 - a) + 0.5, 0, 255).astype(np.uint8)
    keep = subject == 1
    out[keep] = rgb[keep]
    return out


def levels(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    lum = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lo, hi = np.percentile(lum, LEVELS_CLIP), np.percentile(lum, 100 - LEVELS_CLIP)
    out = np.clip((rgb.astype(np.float32) - lo) * (255.0 / max(1.0, hi - lo)), 0, 255).astype(np.uint8)
    return out, f"levels stretch {lo:.0f}..{hi:.0f} -> 0..255"


def compare_sheet(original: Image.Image, prepared: Image.Image, num: int, notes: list[str]) -> Image.Image:
    box_h = 1300
    o = original.copy(); o.thumbnail((2000, box_h), Image.LANCZOS)
    p = prepared.copy(); p.thumbnail((2000, box_h), Image.LANCZOS)
    w = o.width + p.width + 30
    sheet = Image.new("RGB", (w, box_h + 60 + 24 * len(notes) + 20), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    sheet.paste(o, (10, 46)); sheet.paste(p, (20 + o.width, 46))
    d.text((10, 10), f"#{num}  untouched original ({original.width}x{original.height})", fill=(240, 240, 240), font=font(22, True))
    d.text((20 + o.width, 10), f"prepared portrait ({prepared.width}x{prepared.height})", fill=(255, 235, 120), font=font(22, True))
    for i, n in enumerate(notes):
        d.text((10, box_h + 56 + 24 * i), f"{i + 1}. {n}", fill=(200, 200, 200), font=font(17))
    return sheet


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, required=True)
    ap.add_argument("--blur", type=float, default=0.012, help="background blur sigma as a fraction of width; 0 = off")
    ap.add_argument("--levels", action="store_true")
    args = ap.parse_args()
    photo = next(p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"] if p["num"] == args.num)
    original = C.open_upright(C.RAW / photo["rel"])
    box = a2_crop_box(photo["w"], photo["h"], photo["main_faces"])
    rgb = np.asarray(original.crop(box)).copy()
    notes = [f"Crop to A2 shape: kept x {box[0]}..{box[2]}, y {box[1]}..{box[3]} of {photo['w']}x{photo['h']} "
             f"(trimmed {box[0]} px left, {photo['w'] - box[2]} px right, {box[1]} px top, {photo['h'] - box[3]} px bottom)"]
    notes.append("Straighten: none")
    if args.levels:
        rgb, msg = levels(rgb)
        notes.append("Exposure/contrast: " + msg)
    else:
        lum = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        lo, hi = np.percentile(lum, LEVELS_CLIP), np.percentile(lum, 100 - LEVELS_CLIP)
        notes.append(f"Exposure, contrast, colour balance: none (brightness runs {lo:.0f} to {hi:.0f} of 0-255 and is left as photographed)")
    outdir = C.WORK / "portrait"
    outdir.mkdir(parents=True, exist_ok=True)
    if args.blur > 0:
        faces = faces_in_crop(photo, box)
        mask = subject_mask(rgb, faces)
        before = rgb.copy()
        rgb = blur_background(rgb, mask, args.blur)
        Image.fromarray(mask * 255).save(outdir / f"{args.num}_mask.png")
        diff = np.abs(rgb.astype(np.int16) - before.astype(np.int16)).max(axis=2)
        changed = float((diff > 0).mean() * 100)
        H, W = diff.shape
        face_max = max(int(diff[int(max(0, y0) * H):int(np.ceil(min(1, y1) * H)), int(max(0, x0) * W):int(np.ceil(min(1, x1) * W))].max())
                       for x0, y0, x1, y1 in faces)
        subject_max = int(diff[mask == 1].max())
        print(f"verify: max pixel change inside face boxes = {face_max}, inside subject mask = {subject_max}, changed = {changed:.2f}%")
        if face_max or subject_max:
            raise SystemExit("subject pixels changed - refusing to write the portrait")
        notes.append(f"Background blur: Gaussian sigma {args.blur * rgb.shape[1]:.0f} px, background only, behind a GrabCut subject mask "
                     f"(no AI model); {changed:.1f}% of pixels changed; face boxes and subject mask verified 0 change")
    else:
        notes.append("Background: left as photographed")
    notes.append("Faces: untouched (no reshaping, smoothing, beautification or expression change)")
    prepared = Image.fromarray(rgb)
    prepared.save(outdir / f"{args.num}_prepared.png")
    sheet = compare_sheet(original, prepared, args.num, notes)
    out = C.SHEETS / f"portrait_{args.num}_compare.jpg"
    sheet.save(out, "JPEG", quality=90)
    for n in notes:
        print("-", n)
    print(out, sheet.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
