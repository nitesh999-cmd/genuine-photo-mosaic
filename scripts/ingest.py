"""Scan raw/ and build work/index.json: one record per downloaded file.

Per file: byte hash, upright pixel size, EXIF camera/time, perceptual hash,
sharpness, and a mechanical face COUNT (boxes only; no identity matching).
Writes a JPEG proxy of every readable image (this is also the HEIC conversion).

Usage: python -I ingest.py [--workers N]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import imagehash  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import mz_common as C  # noqa: E402

DETECT_SCALES = (1280, 512)
DETECT_SCORE = 0.6
SHARP_LONG_EDGE = 1024
FACE_SHARP_SIZE = 256
EXIF_IFD = 0x8769
NAME_TIME = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_ ]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})")
NAME_DATE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")

_detector = None


def _init_worker() -> None:
    global _detector
    cv2.setNumThreads(1)
    _detector = cv2.FaceDetectorYN.create(str(C.YUNET), "", (320, 320), DETECT_SCORE, 0.3, 5000)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exif_fields(path: Path) -> dict:
    out = {"make": None, "model": None, "exif_dt": None}
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            out["make"] = str(exif.get(0x010F)).strip() if exif.get(0x010F) else None
            out["model"] = str(exif.get(0x0110)).strip() if exif.get(0x0110) else None
            sub = exif.get_ifd(EXIF_IFD)
            dt = sub.get(0x9003) or exif.get(0x0132)
            out["exif_dt"] = str(dt).strip() if dt else None
            out["format"] = im.format
    except Exception:
        pass
    return out


def time_key(name: str, exif_dt: str | None) -> tuple[str | None, str]:
    """Return (sortable 'YYYYMMDDHHMMSS' or None, source)."""
    if exif_dt:
        digits = re.sub(r"\D", "", exif_dt)
        if len(digits) >= 14 and digits[:4] > "1990":
            return digits[:14], "exif"
    m = NAME_TIME.search(name)
    if m:
        return "".join(m.groups()), "filename"
    m = NAME_DATE.search(name)
    if m:
        return "".join(m.groups()) + "000000", "filename-date"
    return None, "none"


def _iou(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def detect_faces(rgb: np.ndarray) -> list[dict]:
    """Face boxes normalised to 0..1 of the upright image, merged over two scales."""
    h, w = rgb.shape[:2]
    found: list[tuple[float, float, float, float, float]] = []
    for long_edge in DETECT_SCALES:
        s = min(1.0, long_edge / max(w, h))
        sw, sh = max(32, round(w * s)), max(32, round(h * s))
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        _detector.setInputSize((sw, sh))
        _, faces = _detector.detect(bgr)
        if faces is None:
            continue
        for f in faces:
            x, y, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
            found.append((x / sw, y / sh, fw / sw, fh / sh, score))
    found.sort(key=lambda t: -t[4])
    kept: list[tuple] = []
    for cand in found:
        if all(_iou(cand, k) < 0.4 for k in kept):
            kept.append(cand)
    return [
        {"x": round(max(0.0, k[0]), 4), "y": round(max(0.0, k[1]), 4), "w": round(k[2], 4), "h": round(k[3], 4), "score": round(k[4], 3)}
        for k in kept
    ]


def lap_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def face_sharpness(rgb: np.ndarray, faces: list[dict]) -> list[float]:
    h, w = rgb.shape[:2]
    out = []
    for f in faces:
        x0, y0 = int(f["x"] * w), int(f["y"] * h)
        x1, y1 = min(w, int((f["x"] + f["w"]) * w)), min(h, int((f["y"] + f["h"]) * h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            out.append(0.0)
            continue
        crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        crop = cv2.resize(crop, (FACE_SHARP_SIZE, FACE_SHARP_SIZE), interpolation=cv2.INTER_AREA)
        out.append(round(lap_var(crop), 1))
    return out


def process(rel: str) -> dict:
    path = C.RAW / rel
    ext = path.suffix.lower()
    rec: dict = {"rel": rel, "name": path.name, "bytes": path.stat().st_size, "ext": ext}
    if ext in C.VIDEO_EXT:
        rec["kind"] = "video"
        return rec
    if ext not in C.IMAGE_EXT:
        rec["kind"] = "other"
        return rec
    rec["sha256"] = sha256(path)
    rec.update(exif_fields(path))
    rec["time"], rec["time_src"] = time_key(path.name, rec.get("exif_dt"))
    try:
        im = C.open_upright(path)
    except Exception as exc:
        rec["kind"] = "unreadable"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec
    rec["kind"] = "image"
    rec["w"], rec["h"] = im.size
    rec["mp"] = round(im.size[0] * im.size[1] / 1e6, 2)
    proxy = C.fit_long_edge(im, C.PROXY_LONG_EDGE)
    proxy_rel = f"{rec['sha256'][:16]}.jpg"
    proxy.save(C.PROXY / proxy_rel, "JPEG", quality=C.PROXY_QUALITY)
    rec["proxy"] = proxy_rel
    rec["phash"] = str(imagehash.phash(proxy, hash_size=8))
    rec["dhash"] = str(imagehash.dhash(proxy, hash_size=8))
    rgb = np.asarray(im)
    sharp_src = np.asarray(C.fit_long_edge(im, SHARP_LONG_EDGE).convert("L"))
    rec["sharp"] = round(lap_var(sharp_src), 1)
    rec["faces"] = detect_faces(rgb)
    for f, s in zip(rec["faces"], face_sharpness(rgb, rec["faces"])):
        f["sharp"] = s
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    C.PROXY.mkdir(parents=True, exist_ok=True)
    done = {}
    if C.INDEX_JSON.exists():
        done = {r["rel"]: r for r in C.read_json(C.INDEX_JSON)}
    rels = sorted(str(p.relative_to(C.RAW)).replace("\\", "/") for p in C.RAW.rglob("*") if p.is_file())
    todo = [r for r in rels if r not in done]
    print(f"{len(rels)} files under raw/, {len(done)} already indexed, {len(todo)} to process")
    records = [done[r] for r in rels if r in done]
    if todo:
        with Pool(args.workers, initializer=_init_worker) as pool:
            for i, rec in enumerate(pool.imap_unordered(process, todo, chunksize=4), 1):
                records.append(rec)
                if i % 50 == 0 or i == len(todo):
                    print(f"  processed {i}/{len(todo)}", flush=True)
    records.sort(key=lambda r: r["rel"])
    C.write_json(C.INDEX_JSON, records)
    kinds: dict[str, int] = {}
    for r in records:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("index written:", C.INDEX_JSON, "| kinds:", kinds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
