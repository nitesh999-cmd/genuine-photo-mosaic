"""Cut one square tile from every approved photo, keeping both counted faces inside.

Rule: the square must contain both face boxes completely. If the two faces are further
apart than the photo's short side, no square can hold them, so the photo is flagged and
left out (never force-cropped). Otherwise the square is sized between "heads only" and
"whole short side" so the faces are readable but the place is still recognisable.

Output: work/tiles/masters.npy (N x 240 x 240 x 3, plain Lanczos downscales of the real
photos), work/tiles/tiles.json, work/tiles/tile_sheet_NN.jpg (for checking the crops).

Usage: python -I tiles.py [--workers 8]
"""
from __future__ import annotations

import argparse
import math
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import mz_common as C  # noqa: E402

MASTER = 240                 # px, twice the largest tile
HEAD_SIDE, HEAD_UP, HEAD_DOWN = 0.25, 0.45, 0.25   # head box = face box grown by these fractions
EDGE_TOLERANCE = 1.0         # px; a detector box edge is not known to better than this
TILE_DIR = C.WORK / "tiles"


def square_for(photo: dict) -> dict:
    """Return {'box': (x0, y0, x1, y1)} or {'flag': reason}."""
    w, h = photo["w"], photo["h"]
    # a detector box can overhang the frame when the camera itself cut the face; clip it to the photo
    faces = [(max(0.0, f["x"] * w), max(0.0, f["y"] * h), min(float(w), (f["x"] + f["w"]) * w), min(float(h), (f["y"] + f["h"]) * h))
             for f in photo["main_faces"]]
    rx0, ry0 = min(f[0] for f in faces), min(f[1] for f in faces)
    rx1, ry1 = max(f[2] for f in faces), max(f[3] for f in faces)
    short = min(w, h)
    need = max(rx1 - rx0, ry1 - ry0)
    if need > short + EDGE_TOLERANCE:
        return {"flag": f"faces span {need:.0f} px but the photo's short side is {short} px: no square holds both"}
    heads = []
    for x0, y0, x1, y1 in faces:
        fw, fh = x1 - x0, y1 - y0
        heads.append((max(0, x0 - HEAD_SIDE * fw), max(0, y0 - HEAD_UP * fh), min(w, x1 + HEAD_SIDE * fw), min(h, y1 + HEAD_DOWN * fh)))
    hx0, hy0 = min(b[0] for b in heads), min(b[1] for b in heads)
    hx1, hy1 = max(b[2] for b in heads), max(b[3] for b in heads)
    s_min = min(short, max(hx1 - hx0, hy1 - hy0, need))
    side = int(round(min(short, max(s_min, math.sqrt(s_min * short)))))
    cx, cy = ((hx0 + hx1) / 2, (hy0 + hy1) / 2) if s_min < short else ((rx0 + rx1) / 2, (ry0 + ry1) / 2)
    x0 = int(round(min(max(0, cx - side / 2), w - side)))
    y0 = int(round(min(max(0, cy - side / 2), h - side)))
    # the face boxes must be inside; nudge if rounding or the head-centre choice pushed one out
    x0 = int(min(max(x0, math.ceil(rx1 - side)), math.floor(rx0)))
    y0 = int(min(max(y0, math.ceil(ry1 - side)), math.floor(ry0)))
    x0, y0 = max(0, min(x0, w - side)), max(0, min(y0, h - side))
    t = EDGE_TOLERANCE
    inside = x0 <= rx0 + t and y0 <= ry0 + t and x0 + side >= rx1 - t and y0 + side >= ry1 - t
    if not inside:
        return {"flag": "could not place a square that keeps both face boxes inside"}
    return {"box": (x0, y0, x0 + side, y0 + side), "heads_cut": bool(s_min >= short and max(hx1 - hx0, hy1 - hy0) > short)}


def cut(job: tuple[str, tuple[int, int, int, int]]) -> np.ndarray:
    rel, box = job
    im = C.open_upright(C.RAW / rel).crop(box)
    return np.asarray(im.resize((MASTER, MASTER), Image.LANCZOS))


def check_sheets(items: list[dict], masters: np.ndarray) -> int:
    per, cols, cell = 150, 15, 124
    pages = 0
    for start in range(0, len(items), per):
        chunk = items[start:start + per]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell + 4, rows * (cell + 14) + 4), (24, 24, 24))
        d = ImageDraw.Draw(sheet)
        for i, it in enumerate(chunk):
            x, y = 4 + (i % cols) * cell, 4 + (i // cols) * (cell + 14)
            sheet.paste(Image.fromarray(masters[start + i]).resize((120, 120), Image.LANCZOS), (x, y))
            d.text((x + 2, y + 121), f"#{it['num']}", fill=(255, 235, 120))
        pages += 1
        sheet.save(TILE_DIR / f"tile_sheet_{pages:02d}.jpg", quality=85)
    return pages


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    approved = {p["num"] for p in C.read_json(C.WORK / "approved.json")["photos"]}
    photos = [p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"] if p["num"] in approved]
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    usable, flagged = [], []
    for p in photos:
        res = square_for(p)
        if "flag" in res:
            flagged.append({"num": p["num"], "rel": p["rel"], "reason": res["flag"]})
        else:
            usable.append({"num": p["num"], "rel": p["rel"], "box": res["box"], "side": res["box"][2] - res["box"][0],
                           "heads_cut": res["heads_cut"], "w": p["w"], "h": p["h"]})
    with Pool(args.workers) as pool:
        masters = np.stack(pool.map(cut, [(u["rel"], tuple(u["box"])) for u in usable], chunksize=8))
    np.save(TILE_DIR / "masters.npy", masters)
    C.write_json(TILE_DIR / "tiles.json", {"master_px": MASTER, "tiles": usable, "flagged": flagged})
    pages = check_sheets(usable, masters)
    sides = sorted(u["side"] for u in usable)
    print(f"approved photos: {len(photos)} | tiles cut: {len(usable)} | flagged (left out): {len(flagged)}")
    for f in flagged:
        print(f"  flagged #{f['num']}: {f['reason']}")
    print(f"square side px min/median/max: {sides[0]}/{sides[len(sides) // 2]}/{sides[-1]} | upscaled (<{MASTER}px): {sum(1 for s in sides if s < MASTER)}")
    print(f"hair/shoulder trimmed but faces whole: {sum(1 for u in usable if u['heads_cut'])}")
    print(f"masters {masters.shape} -> {TILE_DIR / 'masters.npy'} | check sheets: {pages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
