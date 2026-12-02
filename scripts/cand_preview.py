"""Decision aid for the main-portrait pick (not a mosaic, not a deliverable).

For each candidate: the largest A2-shaped crop of the real photo that keeps both faces,
and the same crop averaged down to the 62 x 88 tile grid (what the mosaic can resolve
from a distance, as a lower bound). Plain crop + downscale only.

Usage: python -I cand_preview.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import mz_common as C  # noqa: E402

A2_ASPECT = 4961 / 7016          # width / height
GRID = (62, 88)                  # ~79-80 px tiles
GRID_BIG = (41, 58)              # 120 px tiles
CELL = 7                         # display px per grid cell
FACE_CENTRE_Y = 0.42             # where the faces sit in the frame, from the top
FONT_DIR = Path(r"C:\Windows\Fonts")


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(str(FONT_DIR / ("arialbd.ttf" if bold else "arial.ttf")), size)
    except OSError:
        return ImageFont.load_default()


def a2_crop_box(w: int, h: int, faces: list[dict]) -> tuple[int, int, int, int]:
    """Largest A2-aspect box inside the photo, positioned on the two faces."""
    if w / h > A2_ASPECT:
        ch, cw = h, round(h * A2_ASPECT)
    else:
        cw, ch = w, round(w / A2_ASPECT)
    x0 = min(f["x"] for f in faces) * w
    x1 = max(f["x"] + f["w"] for f in faces) * w
    y0 = min(f["y"] for f in faces) * h
    y1 = max(f["y"] + f["h"] for f in faces) * h
    left = round((x0 + x1) / 2 - cw / 2)
    top = round((y0 + y1) / 2 - ch * FACE_CENTRE_Y)
    left = max(0, min(w - cw, left))
    top = max(0, min(h - ch, top))
    return left, top, left + cw, top + ch


def measure(photo: dict, box: tuple[int, int, int, int]) -> dict:
    w, h = photo["w"], photo["h"]
    cw, ch = box[2] - box[0], box[3] - box[1]
    out = {"crop_px": (cw, ch), "faces": [], "inside": True}
    for f in photo["main_faces"]:
        fx0, fy0 = f["x"] * w, f["y"] * h
        fx1, fy1 = fx0 + f["w"] * w, fy0 + f["h"] * h
        inside = fx0 >= box[0] and fy0 >= box[1] and fx1 <= box[2] and fy1 <= box[3]
        out["inside"] = out["inside"] and inside
        frac = (fy1 - fy0) / ch
        out["faces"].append({"frac_h": round(frac, 3), "rows_80": round(frac * GRID[1], 1), "rows_120": round(frac * GRID_BIG[1], 1)})
    return out


def main() -> int:
    frozen = C.read_json(C.WORK / "catalog_FROZEN_approval1.json")
    by_num = {p["num"]: p for p in frozen["photos"]}
    cands = C.read_json(C.WORK / "candidates.json")
    disp = (GRID[0] * CELL, GRID[1] * CELL)
    pair_w, pair_h = disp[0] * 2 + 10, disp[1] + 64
    sheet = Image.new("RGB", (2 * pair_w + 30, 2 * pair_h + 30), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(cands):
        p = by_num[c["num"]]
        im = C.open_upright(C.RAW / p["rel"])
        box = a2_crop_box(p["w"], p["h"], p["main_faces"])
        m = measure(p, box)
        crop = im.crop(box)
        shown = crop.resize(disp, Image.LANCZOS)
        blocks = crop.resize(GRID, Image.BOX).resize(disp, Image.NEAREST)
        ox, oy = 10 + (i % 2) * (pair_w + 10), 10 + (i // 2) * (pair_h + 10)
        sheet.paste(shown, (ox, oy))
        sheet.paste(blocks, (ox + disp[0] + 10, oy))
        rows = " and ".join(f"{f['rows_80']:.0f}" for f in m["faces"])
        rows_b = " and ".join(f"{f['rows_120']:.0f}" for f in m["faces"])
        d.text((ox, oy + disp[1] + 6), f"Candidate {c['candidate']}  =  #{p['num']}", fill=(255, 235, 120), font=font(24, bold=True))
        d.text((ox, oy + disp[1] + 38), f"A2 crop {m['crop_px'][0]}x{m['crop_px'][1]} px.  Faces span {rows} tile rows (80 px tiles), {rows_b} (120 px tiles).", fill=(190, 190, 190), font=font(14))
        print(f"cand {c['candidate']} #{p['num']}: photo {p['w']}x{p['h']}, crop {m['crop_px']}, both faces inside={m['inside']}, faces={m['faces']}, upscale to A2 x{7016 / m['crop_px'][1]:.2f}")
    out = C.SHEETS / "candidates_a2_preview.jpg"
    sheet.save(out, "JPEG", quality=90)
    print(out, sheet.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
