"""Neutral evidence pack for choosing between the tile-size variants.

For each variant: how the printed A2 sheet resolves at 3 m and 1.5 m (the sheet scaled
to what a normal eye can separate at that distance, about 1 arc-minute), a similarity
score against the portrait at those scales, and how large the faces inside the tiles
are on paper. No opinion is produced here.

Usage: python -I evidence.py <portrait number>
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import mz_common as C  # noqa: E402
from cand_preview import font  # noqa: E402

Image.MAX_IMAGE_PIXELS = 250_000_000
VARIANTS = (79, 98, 120)
A2_W_MM = 420.0
ARC_MIN = 0.000290888          # radians
DISTANCES_M = (3.0, 1.5)
OUT = C.SHEETS / "judges"


def resolvable_px(distance_m: float) -> int:
    """Pixels across the 420 mm sheet that the eye can separate at this distance."""
    return int(round(A2_W_MM / (distance_m * 1000 * ARC_MIN)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    va, vb, cov = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"))


def face_mm_stats(tile_mm: float) -> dict:
    meta = C.read_json(C.WORK / "tiles" / "tiles.json")["tiles"]
    cat = {p["num"]: p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"]}
    smaller = []
    for t in meta:
        p = cat[t["num"]]
        smaller.append(min(f["h"] * p["h"] for f in p["main_faces"]) / t["side"] * tile_mm)
    arr = np.array(smaller)
    return {"median_mm": round(float(np.median(arr)), 2), "p10_mm": round(float(np.percentile(arr, 10)), 2),
            "share_under_1mm": round(float((arr < 1.0).mean()), 3), "share_2mm_or_more": round(float((arr >= 2.0).mean()), 3)}


def main() -> int:
    num = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    portrait = Image.open(C.WORK / "portrait" / f"{num}_prepared.png").convert("RGB")
    report = {}
    sheets = {t: Image.open(next(C.OUT.glob(f"mosaic_{num}_{t}px_a??.png"))).convert("RGB") for t in VARIANTS}
    for d in DISTANCES_M:
        w = resolvable_px(d)
        tag = str(d).replace(".", "p")
        views = {}
        for t, sheet in sheets.items():
            side = C.read_json(next(C.OUT.glob(f"mosaic_{num}_{t}px_a??.json")))
            ox, oy = side["origin_px"]
            area = sheet.crop((ox, oy, ox + side["cols"] * t, oy + side["rows"] * t))
            h = round(w * area.height / area.width)
            view = area.resize((w, h), Image.LANCZOS)
            g = side["portrait_grid_crop"]
            ref = portrait.crop(tuple(g)).resize((w, h), Image.LANCZOS)
            report.setdefault(str(t), {})[f"ssim_vs_portrait_at_{tag}m"] = round(ssim(gray(view), gray(ref)), 4)
            views[t] = view
            view.save(OUT / f"distance_{tag}m_{t}px.jpg", quality=92)
        h = max(v.height for v in views.values())
        strip = Image.new("RGB", (len(views) * (w + 12) + 12, h + 44), (30, 30, 30))
        dr = ImageDraw.Draw(strip)
        for i, (t, v) in enumerate(views.items()):
            strip.paste(v, (12 + i * (w + 12), 34))
            dr.text((12 + i * (w + 12), 6), f"{t} px tiles, as resolved at {d} m", fill=(255, 235, 120), font=font(18, True))
        strip.save(OUT / f"distance_{tag}m_all.jpg", quality=92)
    for t in VARIANTS:
        mm = round(t / (4961 / A2_W_MM), 2)
        report[str(t)].update({"tile_mm": mm, "smaller_face_in_tile": face_mm_stats(mm)})
    C.write_json(OUT / "metrics.json", report)
    for t, r in report.items():
        print(t, "px:", r)
    print("resolvable px across the sheet:", {d: resolvable_px(d) for d in DISTANCES_M})
    return 0


if __name__ == "__main__":
    sys.exit(main())
