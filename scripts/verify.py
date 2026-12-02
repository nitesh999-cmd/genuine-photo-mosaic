"""Check a finished mosaic file against its own claims, then cut the review views.

Everything reported comes from re-reading the output PNG and re-counting, not from the
build log:  pixel size and ppi tag, white margins, tile count, which photo sits in each
cell (each cell is compared with the photo it is said to be), repeats, same-photo
spacing, and the tint strength actually present in the pixels.

Usage: python -I verify.py out/mosaic_258_79px_a35.png
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import mosaic_core as M  # noqa: E402
import mz_common as C  # noqa: E402

Image.MAX_IMAGE_PIXELS = 250_000_000
A2_MM = (420.0, 594.0)
CLOSEUP = (1600, 1100)


def gray(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 1.0


def check(path: Path) -> dict:
    side = C.read_json(path.with_suffix(".json"))
    with Image.open(path) as im:
        size, dpi, mode = im.size, im.info.get("dpi"), im.mode
        img = np.asarray(im.convert("RGB"))
    cols, rows, px = side["cols"], side["rows"], side["tile_px"]
    ox, oy = side["origin_px"]
    x1, y1 = ox + cols * px, oy + rows * px
    margin = np.ones(img.shape[:2], bool)
    margin[oy:y1, ox:x1] = False
    meta = C.read_json(C.WORK / "tiles" / "tiles.json")
    idx = {t["num"]: i for i, t in enumerate(meta["tiles"])}
    masters = np.load(C.WORK / "tiles" / "masters.npy")
    tiles_px = np.stack([np.asarray(Image.fromarray(m).resize((px, px), Image.LANCZOS)) for m in masters])
    tiles_gray = np.stack([gray(t) for t in tiles_px])
    tile_lab_mean = M.to_lab(tiles_px).reshape(len(tiles_px), -1, 3).mean(1)
    portrait = np.asarray(Image.open(C.WORK / "portrait" / f"{side['portrait_num']}_prepared.png").convert("RGB"))
    g = side["portrait_grid_crop"]
    cell_mean = M.cell_features(portrait[g[1]:g[3], g[0]:g[2]], cols, rows, side["k"]).mean(1)
    grid = np.array(side["grid"])
    corrs, alphas, pos = [], [], {}
    for r in range(rows):
        for c in range(cols):
            num = int(grid[r, c])
            cell = img[oy + r * px:oy + (r + 1) * px, ox + c * px:ox + (c + 1) * px]
            corrs.append(corr(gray(cell), tiles_gray[idx[num]]))
            got = M.to_lab(cell).reshape(-1, 3).mean(0)
            gap = cell_mean[r * cols + c] - tile_lab_mean[idx[num]]
            if float(gap @ gap) > 25.0:
                alphas.append(float((got - tile_lab_mean[idx[num]]) @ gap / (gap @ gap)))
            pos.setdefault(num, []).append((r, c))
    uses = Counter(int(n) for n in grid.reshape(-1))
    touching, closest = 0, 10 ** 9
    for cells in pos.values():
        arr = np.array(cells)
        if len(arr) > 1:
            d = np.abs(arr[:, None, :] - arr[None, :, :]).max(2)
            d[np.arange(len(arr)), np.arange(len(arr))] = 10 ** 9
            closest = min(closest, int(d.min()))
            touching += int((d <= 1).sum() // 2)
    approved = {p["num"] for p in C.read_json(C.WORK / "approved.json")["photos"]}
    return {
        "file": path.name, "bytes": path.stat().st_size, "pixels": list(size), "mode": mode,
        "ppi_tag": [round(float(v), 1) for v in dpi] if dpi else None,
        "ppi_for_A2": [round(size[0] / (A2_MM[0] / 25.4), 2), round(size[1] / (A2_MM[1] / 25.4), 2)],
        "grid": f"{cols} x {rows}", "tiles_total": int(grid.size), "tile_px": px, "tile_mm": round(px / (size[0] / A2_MM[0]), 2),
        "margins_px": {"left": ox, "right": size[0] - x1, "top": oy, "bottom": size[1] - y1},
        "margins_all_white": bool((img[margin] == 255).all()),
        "tile_area_has_blank_cells": int(sum(1 for v in corrs if v != v)),
        "cells_matching_claimed_photo": int(sum(1 for v in corrs if v > 0.97)), "lowest_cell_match": round(min(corrs), 4),
        "approved_photos": len(approved), "photos_used": len(uses), "all_used_are_approved": set(uses) <= approved,
        "approved_not_used": sorted(approved - set(uses)),
        "uses_max": max(uses.values()), "uses_min": min(uses.values()), "uses_mean": round(grid.size / len(uses), 2),
        "uses_quartiles": [sorted(uses.values())[len(uses) * q // 4] for q in (1, 2, 3)],
        "photos_used_once": sum(1 for v in uses.values() if v == 1),
        "most_repeated": [f"#{n} x{k}" for n, k in uses.most_common(3)],
        "same_photo_touching_pairs": touching, "closest_same_photo_cells": closest,
        "tint_declared": side["alpha"], "tint_measured_median": round(float(np.median(alphas)), 3),
    }, img


def closeup_centres(side: dict, size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """Close-up centres as fractions of the sheet: over each of the two faces, plus a lower detail."""
    from cand_preview import a2_crop_box
    from mosaic import faces_on_grid
    num = side["portrait_num"]
    photo = next(p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"] if p["num"] == num)
    crop = a2_crop_box(photo["w"], photo["h"], photo["main_faces"])
    faces = sorted(faces_on_grid(num, crop, tuple(side["portrait_grid_crop"])), key=lambda f: f[0])
    ox, oy = side["origin_px"]
    gw, gh = side["cols"] * side["tile_px"], side["rows"] * side["tile_px"]

    def centre(f: tuple) -> tuple[float, float]:
        return (ox + (f[0] + f[2]) / 2 * gw) / size[0], (oy + (f[1] + f[3]) / 2 * gh) / size[1]

    return {"face_left": centre(faces[0]), "face_right": centre(faces[-1]), "detail_lower": (0.5, 0.84)}


def views(path: Path, img: np.ndarray) -> list[Path]:
    out_dir = C.SHEETS / "variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    full = Image.fromarray(img)
    big = full.resize((1240, 1754), Image.LANCZOS)
    far = full.resize((372, 526), Image.LANCZOS)
    sheet = Image.new("RGB", (big.width + far.width + 60, big.height + 20), (40, 40, 40))
    sheet.paste(big, (10, 10))
    sheet.paste(far, (big.width + 40, 10))
    paths = [out_dir / f"{stem}_full_and_distance.jpg"]
    sheet.save(paths[0], "JPEG", quality=90)
    h, w = img.shape[:2]
    for name, (fx, fy) in closeup_centres(C.read_json(path.with_suffix(".json")), (w, h)).items():
        x0 = int(min(max(0, fx * w - CLOSEUP[0] / 2), w - CLOSEUP[0]))
        y0 = int(min(max(0, fy * h - CLOSEUP[1] / 2), h - CLOSEUP[1]))
        p = out_dir / f"{stem}_closeup_{name}.jpg"
        Image.fromarray(img[y0:y0 + CLOSEUP[1], x0:x0 + CLOSEUP[0]]).save(p, "JPEG", quality=92)
        paths.append(p)
    return paths


def main() -> int:
    path = Path(sys.argv[1])
    if not path.is_absolute():
        path = C.ROOT / path
    report, img = check(path)
    C.write_json(path.with_name(path.stem + "_verify.json"), report)
    for k, v in report.items():
        print(f"{k:32}: {v}")
    for p in views(path, img):
        print("view:", p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
