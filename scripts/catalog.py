"""Build work/catalog.json from work/index.json.

1. Drop exact duplicates (same file hash).
2. Group near-duplicates and bursts (perceptual hash, plus capture-time gap for bursts);
   keep one per group, list the rest as dropped.
3. Flag kept photos that are small, soft, or where the mechanical face count is not
   exactly two main faces.
4. Number every kept photo (1..N, oldest first). Numbers are stable for this catalog.

Usage: python -I catalog.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mz_common as C  # noqa: E402
from faces_rule import main_faces  # noqa: E402

NEAR_PHASH = 8        # Hamming distance (of 64) treated as the same picture at any time
NEAR_DHASH = 14
BURST_SECONDS = 6     # shots this close in time are burst candidates
BURST_PHASH = 18
TIMED_SOURCES = {"exif", "filename"}   # a date-only filename has no clock time, so no burst test
SMALL_SHORT_SIDE = 1000   # px
SMALL_MP = 2.0
SOFT_FACE_SHARP = 20.0    # Laplacian variance of a face crop normalised to 256 px (calibrated by eye on this set)
SOFT_GLOBAL_SHARP = 40.0  # used only when no main face was found


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def parse_time(t: str | None) -> datetime | None:
    if not t:
        return None
    try:
        return datetime.strptime(t, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def enrich(rec: dict) -> dict:
    mains = main_faces(rec["faces"], rec["w"], rec["h"])
    rec["n_main"] = len(mains)
    rec["n_det"] = len(rec["faces"])
    rec["main_faces"] = mains
    rec["face_sharp"] = round(min(f["sharp"] for f in mains), 1) if mains else None
    rec["min_face_px"] = round(min(f["h"] * rec["h"] for f in mains)) if mains else 0
    rec["dt"] = parse_time(rec.get("time"))
    return rec


def same_picture(a: dict, b: dict) -> bool:
    ph = hamming(a["phash"], b["phash"])
    if ph <= NEAR_PHASH and hamming(a["dhash"], b["dhash"]) <= NEAR_DHASH:
        return True
    timed = a["time_src"] in TIMED_SOURCES and b["time_src"] in TIMED_SOURCES
    if timed and a["dt"] and b["dt"] and abs((a["dt"] - b["dt"]).total_seconds()) <= BURST_SECONDS:
        return ph <= BURST_PHASH
    return False


def cluster(recs: list[dict]) -> list[list[dict]]:
    """Greedy grouping in capture order: join a group when similar to any member."""
    ordered = sorted(recs, key=lambda r: (r["time"] or "99999999999999", r["rel"]))
    groups: list[list[dict]] = []
    for rec in ordered:
        home = None
        for g in reversed(groups[-40:]):
            if any(same_picture(rec, m) for m in g):
                home = g
                break
        if home is None:
            for g in groups[:-40]:
                if any(hamming(rec["phash"], m["phash"]) <= NEAR_PHASH and hamming(rec["dhash"], m["dhash"]) <= NEAR_DHASH for m in g):
                    home = g
                    break
        if home is None:
            groups.append([rec])
        else:
            home.append(rec)
    return groups


def keeper_key(rec: dict):
    sharp = rec["face_sharp"] if rec["face_sharp"] is not None else rec["sharp"]
    return (rec["n_main"] == 2, round(rec["mp"], 1), sharp)


def flags_for(rec: dict) -> list[str]:
    out = []
    if min(rec["w"], rec["h"]) < SMALL_SHORT_SIDE or rec["mp"] < SMALL_MP:
        out.append(f"small {rec['w']}x{rec['h']}")
    if rec["n_main"] != 2:
        out.append(f"faces={rec['n_main']}")
    if rec["face_sharp"] is not None and rec["face_sharp"] < SOFT_FACE_SHARP:
        out.append(f"soft face {rec['face_sharp']:.0f}")
    elif rec["face_sharp"] is None and rec["sharp"] < SOFT_GLOBAL_SHARP:
        out.append(f"soft {rec['sharp']:.0f}")
    return out


def slim(rec: dict) -> dict:
    keys = ("rel", "name", "sha256", "w", "h", "mp", "time", "time_src", "make", "model", "proxy", "phash",
            "sharp", "face_sharp", "min_face_px", "n_main", "n_det", "main_faces", "faces")
    return {k: rec.get(k) for k in keys}


def main() -> int:
    index = C.read_json(C.INDEX_JSON)
    images = [enrich(r) for r in index if r["kind"] == "image"]
    skipped = [{"rel": r["rel"], "kind": r["kind"], "error": r.get("error")} for r in index if r["kind"] != "image"]

    by_hash: dict[str, list[dict]] = {}
    for r in images:
        by_hash.setdefault(r["sha256"], []).append(r)
    unique, dropped = [], []
    for same in by_hash.values():
        same.sort(key=lambda r: r["rel"])
        unique.append(same[0])
        dropped += [{"rel": r["rel"], "reason": "exact duplicate (same file hash)", "of_rel": same[0]["rel"]} for r in same[1:]]

    kept = []
    for g in cluster(unique):
        best = max(g, key=keeper_key)
        best["group_size"] = len(g)
        kept.append(best)
        dropped += [{"rel": r["rel"], "reason": "near-duplicate / burst", "of_rel": best["rel"],
                     "phash_dist": hamming(r["phash"], best["phash"])} for r in g if r is not best]

    kept.sort(key=lambda r: (r["time"] or "99999999999999", r["rel"]))
    num_of = {}
    photos = []
    for n, r in enumerate(kept, 1):
        num_of[r["rel"]] = n
        item = slim(r)
        item.update({"num": n, "group_size": r["group_size"], "flags": flags_for(r)})
        photos.append(item)
    for d in dropped:
        d["of_num"] = num_of.get(d["of_rel"])
    near = sorted((d for d in dropped if d["reason"].startswith("near")), key=lambda d: (d["of_num"], d["rel"]))
    for i, d in enumerate(near, 1):
        d["drop_id"] = f"D{i}"

    catalog = {"photos": photos, "dropped": dropped, "skipped": skipped,
               "rules": {"NEAR_PHASH": NEAR_PHASH, "NEAR_DHASH": NEAR_DHASH, "BURST_SECONDS": BURST_SECONDS,
                         "BURST_PHASH": BURST_PHASH, "SMALL_SHORT_SIDE": SMALL_SHORT_SIDE, "SMALL_MP": SMALL_MP,
                         "SOFT_FACE_SHARP": SOFT_FACE_SHARP, "SOFT_GLOBAL_SHARP": SOFT_GLOBAL_SHARP}}
    C.write_json(C.CATALOG_JSON, catalog)

    clean = [p for p in photos if not p["flags"]]
    print(f"files indexed        : {len(index)}  (images {len(images)}, not images {len(skipped)})")
    print(f"exact duplicates     : {sum(1 for d in dropped if d['reason'].startswith('exact'))}")
    print(f"near-dup/burst drops : {sum(1 for d in dropped if d['reason'].startswith('near'))}")
    print(f"kept (numbered)      : {len(photos)}")
    print(f"  proposed (no flags): {len(clean)}")
    print(f"  flagged            : {len(photos) - len(clean)}")
    tally: dict[str, int] = {}
    for p in photos:
        for f in p["flags"]:
            key = f.split()[0] if not f.startswith("faces") else f
            tally[key] = tally.get(key, 0) + 1
    print("  flag tally         :", dict(sorted(tally.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
