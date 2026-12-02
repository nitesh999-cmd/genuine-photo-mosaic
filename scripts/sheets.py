"""Numbered contact sheets for Approval 1.

  sheets/proposed_NN.jpg   kept photos with no flags (the proposed set)
  sheets/flagged_NN.jpg    kept photos with a flag (small / soft / face count not 2), reason printed
  sheets/portrait_candidates.jpg   four main-portrait candidates (sharpness and face size only)
  sheets/dropped.txt       every dropped duplicate / burst frame and which number it lost to

Thumbnails are plain downscaled copies of the real photos (no enhancement).
Usage: python -I sheets.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import mz_common as C  # noqa: E402

COLS, ROWS = 8, 6
BOX = 228
LABEL_H = 26
GAP = 8
HEADER_H = 44
BG = (24, 24, 24)
CELL_BG = (52, 52, 52)
CANDIDATE_GAP_MIN = 10       # minutes: candidates must come from different moments
CAND_BOX = (880, 1100)
FONT_DIR = Path(r"C:\Windows\Fonts")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def thumb(photo: dict, box: tuple[int, int]) -> Image.Image:
    im = Image.open(C.PROXY / photo["proxy"]).convert("RGB")
    im.thumbnail(box, Image.LANCZOS)
    return im


def nice_date(t: str | None) -> str:
    if not t:
        return "no date"
    try:
        return datetime.strptime(t, "%Y%m%d%H%M%S").strftime("%d %b %Y")
    except ValueError:
        return "no date"


def label_of(photo: dict) -> str:
    return photo.get("label") or f"#{photo['num']}"


def note_of(photo: dict, with_flags: bool) -> str:
    if photo.get("note"):
        return photo["note"]
    if not with_flags:
        return nice_date(photo["time"])
    return ", ".join(f if f.startswith("faces") else f.split(" ")[0] for f in photo["flags"])


def draw_cell(sheet: Image.Image, d: ImageDraw.ImageDraw, photo: dict, x: int, y: int, with_flags: bool) -> None:
    d.rectangle([x, y, x + BOX, y + BOX], fill=CELL_BG)
    t = thumb(photo, (BOX, BOX))
    sheet.paste(t, (x + (BOX - t.width) // 2, y + (BOX - t.height) // 2))
    num = label_of(photo)
    d.text((x + 2, y + BOX + 2), num, fill=(255, 235, 120), font=font(19, bold=True))
    num_w = d.textlength(num, font=font(19, bold=True))
    d.text((x + 8 + num_w, y + BOX + 7), note_of(photo, with_flags), fill=(255, 150, 130) if with_flags else (170, 170, 170), font=font(13))


def make_sheets(photos: list[dict], prefix: str, title: str, with_flags: bool) -> list[Path]:
    per = COLS * ROWS
    paths = []
    pages = [photos[i:i + per] for i in range(0, len(photos), per)] or []
    for pi, page in enumerate(pages, 1):
        rows = (len(page) + COLS - 1) // COLS
        w = GAP + COLS * (BOX + GAP)
        h = HEADER_H + rows * (BOX + LABEL_H + GAP) + GAP
        sheet = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(sheet)
        head = f"{title}  -  sheet {pi} of {len(pages)}  -  {label_of(page[0])} to {label_of(page[-1])}  ({len(photos)} photos in this set)"
        d.text((GAP, 10), head, fill=(240, 240, 240), font=font(22, bold=True))
        for i, p in enumerate(page):
            x = GAP + (i % COLS) * (BOX + GAP)
            y = HEADER_H + (i // COLS) * (BOX + LABEL_H + GAP)
            draw_cell(sheet, d, p, x, y, with_flags)
        out = C.SHEETS / f"{prefix}_{pi:02d}.jpg"
        sheet.save(out, "JPEG", quality=86)
        paths.append(out)
    return paths


def pct_rank(values: list[float]) -> dict[float, float]:
    ordered = sorted(values)
    n = max(1, len(ordered) - 1)
    return {v: ordered.index(v) / n for v in set(values)}


def pick_candidates(proposed: list[dict], k: int = 4) -> list[dict]:
    """Rank by face size and face sharpness only; skip shots within minutes of a better one."""
    pool = [p for p in proposed if p["n_main"] == 2 and p["face_sharp"] is not None]
    size_rank = pct_rank([p["min_face_px"] for p in pool])
    sharp_rank = pct_rank([p["face_sharp"] for p in pool])
    for p in pool:
        p["cand_score"] = round(size_rank[p["min_face_px"]] + sharp_rank[p["face_sharp"]], 4)
    chosen: list[dict] = []
    for p in sorted(pool, key=lambda q: -q["cand_score"]):
        clash = False
        for c in chosen:
            if p["time"] and c["time"]:
                a = datetime.strptime(p["time"], "%Y%m%d%H%M%S")
                b = datetime.strptime(c["time"], "%Y%m%d%H%M%S")
                clash = clash or abs((a - b).total_seconds()) < CANDIDATE_GAP_MIN * 60
        if not clash:
            chosen.append(p)
        if len(chosen) == k:
            break
    return chosen


def candidate_sheet(cands: list[dict]) -> Path:
    bw, bh = CAND_BOX
    w = GAP + len(cands) * (bw + GAP)
    h = HEADER_H + bh + 70 + GAP
    sheet = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(sheet)
    d.text((GAP, 10), "Main portrait candidates (ranked on face size and face sharpness only)", fill=(240, 240, 240), font=font(22, bold=True))
    for i, p in enumerate(cands):
        x = GAP + i * (bw + GAP)
        d.rectangle([x, HEADER_H, x + bw, HEADER_H + bh], fill=CELL_BG)
        t = thumb(p, (bw, bh))
        sheet.paste(t, (x + (bw - t.width) // 2, HEADER_H + (bh - t.height) // 2))
        d.text((x + 4, HEADER_H + bh + 6), f"Candidate {i + 1}  =  #{p['num']}", fill=(255, 235, 120), font=font(26, bold=True))
        info = f"{p['w']}x{p['h']} px, {nice_date(p['time'])}, smaller face {p['min_face_px']} px tall, face sharpness {p['face_sharp']:.0f}"
        d.text((x + 4, HEADER_H + bh + 40), info, fill=(190, 190, 190), font=font(16))
    out = C.SHEETS / "portrait_candidates.jpg"
    sheet.save(out, "JPEG", quality=90)
    return out


def dropped_items(catalog: dict) -> list[dict]:
    """Burst / near-duplicate frames that lost to a kept photo, as sheet cells labelled D1, D2..."""
    index = {r["rel"]: r for r in C.read_json(C.INDEX_JSON)}
    drops = sorted((d for d in catalog["dropped"] if d.get("drop_id")), key=lambda d: int(d["drop_id"][1:]))
    return [{"label": d["drop_id"], "note": f"lost to #{d['of_num']}", "proxy": index[d["rel"]]["proxy"],
             "time": index[d["rel"]].get("time"), "flags": []} for d in drops]


def write_dropped(catalog: dict) -> Path:
    lines = ["Dropped files (not in the numbered set)", ""]
    for d in sorted(catalog["dropped"], key=lambda x: (x.get("of_num") or 0, x["rel"])):
        dist = f", hash distance {d['phash_dist']}" if "phash_dist" in d else ""
        lines.append(f"{d.get('drop_id', '--')}  {d['rel']}  ->  {d['reason']}; kept #{d.get('of_num')} instead{dist}")
    lines += ["", "Files that are not still images (skipped)", ""]
    lines += [f"{s['rel']}  ->  {s['kind']} {s.get('error') or ''}" for s in catalog["skipped"]] or ["(none)"]
    out = C.SHEETS / "dropped.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    catalog = C.read_json(C.CATALOG_JSON)
    C.SHEETS.mkdir(parents=True, exist_ok=True)
    for old in C.SHEETS.glob("*.jpg"):
        old.unlink()
    photos = catalog["photos"]
    proposed = [p for p in photos if not p["flags"]]
    flagged = [p for p in photos if p["flags"]]
    a = make_sheets(proposed, "proposed", "PROPOSED SET", with_flags=False)
    b = make_sheets(flagged, "flagged", "FLAGGED - left out unless you restore them", with_flags=True)
    dsheets = make_sheets(dropped_items(catalog), "dropped", "DROPPED burst / near-duplicate frames", with_flags=True)
    print(f"dropped : {len(dropped_items(catalog))} frames on {len(dsheets)} sheet(s)")
    cands = pick_candidates(proposed)
    c = candidate_sheet(cands) if cands else None
    C.write_json(C.WORK / "candidates.json", [{"candidate": i + 1, "num": p["num"], "rel": p["rel"], "score": p["cand_score"]} for i, p in enumerate(cands)])
    dropped = write_dropped(catalog)
    print(f"proposed: {len(proposed)} photos on {len(a)} sheet(s)")
    print(f"flagged : {len(flagged)} photos on {len(b)} sheet(s)")
    print("candidates:", [(i + 1, f"#{p['num']}", p["min_face_px"], p["face_sharp"]) for i, p in enumerate(cands)], "->", c)
    print("dropped list:", dropped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
