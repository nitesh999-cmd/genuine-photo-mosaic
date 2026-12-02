"""Calibration views (for tuning thresholds only; not deliverables).
Usage: python -I calib_debug.py soft      -> work/debug/calib_soft.jpg   (face crops across the sharpness range)
       python -I calib_debug.py groups    -> work/debug/calib_groups.jpg (largest near-duplicate groups)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw  # noqa: E402

import mz_common as C  # noqa: E402

CROP = 200


def face_crop(photo: dict, face: dict) -> Image.Image:
    im = Image.open(C.PROXY / photo["proxy"]).convert("RGB")
    w, h = im.size
    box = (int(face["x"] * w), int(face["y"] * h), int((face["x"] + face["w"]) * w), int((face["y"] + face["h"]) * h))
    return im.crop(box).resize((CROP, CROP), Image.LANCZOS)


def soft_view(photos: list[dict]) -> Image.Image:
    pool = sorted((p for p in photos if p["n_main"] == 2), key=lambda p: p["face_sharp"])
    picks = [pool[int(len(pool) * q)] for q in (0.0, 0.03, 0.06, 0.1, 0.14, 0.18, 0.22, 0.27, 0.32, 0.4, 0.5, 0.7)]
    sheet = Image.new("RGB", (len(picks) * (CROP + 6), 2 * (CROP + 22)), "white")
    d = ImageDraw.Draw(sheet)
    for i, p in enumerate(picks):
        for j, f in enumerate(p["main_faces"][:2]):
            x, y = i * (CROP + 6), j * (CROP + 22)
            sheet.paste(face_crop(p, f), (x, y))
            d.text((x + 2, y + CROP + 3), f"#{p['num']} s={f['sharp']:.0f} px={round(f['h'] * p['h'])}", fill=(0, 0, 0))
    return sheet


def groups_view(catalog: dict) -> Image.Image:
    index = {r["rel"]: r for r in C.read_json(C.INDEX_JSON)}
    by_keeper: dict[int, list[dict]] = {}
    for d in catalog["dropped"]:
        if d["reason"].startswith("near"):
            by_keeper.setdefault(d["of_num"], []).append(d)
    biggest = sorted(by_keeper.items(), key=lambda kv: -len(kv[1]))[:7]
    num = {p["num"]: p for p in catalog["photos"]}
    cell = 150
    sheet = Image.new("RGB", (12 * (cell + 4), len(biggest) * (cell + 20)), "white")
    d = ImageDraw.Draw(sheet)
    for row, (keeper_num, drops) in enumerate(biggest):
        members = [("KEEP #%d" % keeper_num, num[keeper_num]["proxy"])] + [("d=%s" % x.get("phash_dist"), index[x["rel"]]["proxy"]) for x in drops]
        for col, (label, proxy) in enumerate(members[:12]):
            im = Image.open(C.PROXY / proxy).convert("RGB")
            im.thumbnail((cell, cell))
            sheet.paste(im, (col * (cell + 4), row * (cell + 20)))
            d.text((col * (cell + 4) + 2, row * (cell + 20) + cell + 3), label, fill=(0, 0, 0))
    return sheet


def main() -> int:
    mode = sys.argv[1]
    catalog = C.read_json(C.CATALOG_JSON)
    out = C.WORK / "debug" / f"calib_{mode}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    img = soft_view(catalog["photos"]) if mode == "soft" else groups_view(catalog)
    img.save(out, quality=85)
    print(out, img.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
