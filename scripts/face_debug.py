"""Draw the mechanical face-count boxes on a few photos so the counter can be calibrated.
Usage: python -I face_debug.py <out_name> <rel1> [<rel2> ...]   (rel = path under raw/ or 'idx:<n>' from catalog)
Green = counted as a main face, orange = detected but not counted. No identity matching.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw  # noqa: E402

import ingest  # noqa: E402
import mz_common as C  # noqa: E402
from faces_rule import main_faces  # noqa: E402

CELL = 460


def render(rec: dict) -> Image.Image:
    im = Image.open(C.PROXY / rec["proxy"]).convert("RGB")
    im.thumbnail((CELL, CELL))
    d = ImageDraw.Draw(im)
    w, h = im.size
    mains = {id(f) for f in main_faces(rec["faces"], rec["w"], rec["h"])}
    for f in rec["faces"]:
        col = (0, 255, 0) if id(f) in mains else (255, 150, 0)
        d.rectangle([f["x"] * w, f["y"] * h, (f["x"] + f["w"]) * w, (f["y"] + f["h"]) * h], outline=col, width=3)
    d.rectangle([0, 0, 150, 16], fill=(0, 0, 0))
    d.text((3, 2), f"main={len(mains)} det={len(rec['faces'])}", fill=(255, 255, 0))
    return im


def main() -> int:
    out_name, rels = sys.argv[1], sys.argv[2:]
    index = {r["rel"]: r for r in C.read_json(C.INDEX_JSON)} if C.INDEX_JSON.exists() else {}
    if rels and rels[0].startswith("flag:"):
        # flag:<text>:<count>  -> evenly spaced kept photos whose flags contain <text>
        _, text, count = rels[0].split(":")
        hits = [p["rel"] for p in C.read_json(C.CATALOG_JSON)["photos"] if any(text == f or f.startswith(text + " ") for f in p["flags"])]
        step = max(1, len(hits) // int(count))
        rels = hits[::step][: int(count)]
    elif rels and rels[0].startswith("loose:"):
        # loose:<count> -> photos that pass only because of the looser thresholds (weak or smaller 2nd face)
        count = int(rels[0].split(":")[1])
        hits = []
        for p in C.read_json(C.CATALOG_JSON)["photos"]:
            if p["flags"] or len(p["main_faces"]) != 2:
                continue
            a, b = p["main_faces"]
            ratio = min(a["h"], b["h"]) / max(a["h"], b["h"])
            if ratio < 0.55 or min(a["score"], b["score"]) < 0.8:
                hits.append(p["rel"])
        print("loose-pass photos:", len(hits))
        step = max(1, len(hits) // count)
        rels = hits[::step][:count]
    ingest._init_worker()
    C.PROXY.mkdir(parents=True, exist_ok=True)
    tiles = []
    for rel in rels:
        rec = index.get(rel) or ingest.process(rel)
        tiles.append(render(rec))
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (CELL + 8), rows * (CELL + 8)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (CELL + 8), (i // cols) * (CELL + 8)))
    out = C.WORK / "debug" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=82)
    print(out, sheet.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
