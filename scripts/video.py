"""Reveal video, rendered locally from the real photos and the approved mosaic.

Sequence: a quickening run of individual photos, the last of which is a tile in the
mosaic; the camera then pulls back from that tile until the whole portrait is visible.
Every frame is a crop/resize of real pixels (photos or the tinted mosaic). No generated
frames, no third-party service, no audio.

Usage: python -I video.py --variant 98
Writes deliver/Mosaic_reveal_1080x1920.mp4
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import hires as H  # noqa: E402
import mz_common as C  # noqa: E402

W, HGT, FPS, SS = 1080, 1920, 30, 2
BG = (14, 14, 14)
MONTAGE_SECONDS = (0.80, 0.70, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30, 0.30)
HERO_SECONDS, FADE_SECONDS, ZOOM_SECONDS, HOLD_SECONDS = 0.9, 0.5, 12.0, 3.0
PATCH_HALF = (4, 6)             # hero patch = 9 x 13 tiles rendered at 1024 px per tile
PATCH_PX = 1024
BASE_PX = 400                   # tile size of the deep-zoom render
FINAL_WIDTH = 1040              # on-screen width of the whole mosaic at the end
PUSH_IN = 0.04                  # gentle scale-up while a single photo is on screen


def smoother(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (x * 6 - 15) + 10)


def pick_hero(side: dict, tiles: dict[int, dict], faces: dict[int, float]) -> tuple[int, int]:
    """Cell near the middle whose photo has the largest faces and needs no upscaling."""
    cols, rows = side["cols"], side["rows"]
    best, where = -1.0, (rows // 2, cols // 2)
    for r in range(PATCH_HALF[1] + 2, rows - PATCH_HALF[1] - 2):
        for c in range(PATCH_HALF[0] + 2, cols - PATCH_HALF[0] - 2):
            num = side["grid"][r][c]
            if tiles[num]["side"] < PATCH_PX:
                continue
            off = math.hypot((c + 0.5) / cols - 0.5, (r + 0.5) / rows - 0.45)
            score = faces[num] * (1.0 - 1.2 * off)
            if score > best:
                best, where = score, (r, c)
    return where


def photo_frame(square: np.ndarray, progress: float) -> np.ndarray:
    """One photo (1080 square) centred on the dark frame, with a slight push-in."""
    scale = 1.0 + PUSH_IN * progress
    big = cv2.resize(square, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    o = (big.shape[0] - W) // 2
    frame = np.full((HGT, W, 3), BG, np.uint8)
    frame[(HGT - W) // 2:(HGT + W) // 2] = big[o:o + W, o:o + W]
    return frame


class Camera:
    def __init__(self, side: dict, levels: dict[int, np.ndarray], patches: dict[int, np.ndarray], hero: tuple[int, int]):
        self.cols, self.rows = side["cols"], side["rows"]
        self.levels, self.patches = levels, patches
        self.hero = (hero[1] + 0.5, hero[0] + 0.5)                 # x, y in tile units
        self.patch_origin = (hero[1] - PATCH_HALF[0], hero[0] - PATCH_HALF[1])
        self.s0, self.s1 = float(W), FINAL_WIDTH / self.cols

    def source(self, s2: float, cx: float, cy: float) -> tuple[np.ndarray, int, tuple[float, float]]:
        half_w, half_h = (W * SS / 2) / s2, (HGT * SS / 2) / s2
        px0, py0 = self.patch_origin
        inside = (cx - half_w >= px0 and cx + half_w <= px0 + 2 * PATCH_HALF[0] + 1 and
                  cy - half_h >= py0 and cy + half_h <= py0 + 2 * PATCH_HALF[1] + 1)
        if s2 > BASE_PX and inside:
            px = PATCH_PX if s2 > PATCH_PX // 2 else PATCH_PX // 2
            return self.patches[px], px, (float(px0), float(py0))
        for px in sorted(self.levels):
            if px >= s2:
                return self.levels[px], px, (0.0, 0.0)
        return self.levels[max(self.levels)], max(self.levels), (0.0, 0.0)

    def frame(self, u: float) -> np.ndarray:
        s = self.s0 * (self.s1 / self.s0) ** u
        drift = u * self.s1 / s
        cx = self.hero[0] + (self.cols / 2 - self.hero[0]) * drift
        cy = self.hero[1] + (self.rows / 2 - self.hero[1]) * drift
        s2 = s * SS
        img, px, (ox, oy) = self.source(s2, cx, cy)
        k = px / s2
        m = np.array([[k, 0, px * (cx - ox) - k * W * SS / 2], [0, k, px * (cy - oy) - k * HGT * SS / 2]], np.float64)
        big = cv2.warpAffine(img, m, (W * SS, HGT * SS), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        return cv2.resize(big, (W, HGT), interpolation=cv2.INTER_AREA)


def build_levels(num: int, variant: int) -> dict[int, np.ndarray]:
    base = np.load(C.WORK / "tiles" / f"deepzoom_{num}_{variant}_{BASE_PX}.npy")
    levels = {BASE_PX: base}
    px = BASE_PX
    while px > 30:
        prev = levels[px]
        px //= 2
        levels[px] = cv2.resize(prev, (prev.shape[1] // 2, prev.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return levels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--num", type=int, required=True)
    args = ap.parse_args()
    side = C.read_json(next(C.OUT.glob(f"mosaic_{args.num}_{args.variant}px_a??.json")))
    tiles = {t["num"]: t for t in C.read_json(H.TILE_DIR / "tiles.json")["tiles"]}
    cat = {p["num"]: p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"]}
    faces = {n: min(f["h"] * cat[n]["h"] for f in cat[n]["main_faces"]) / t["side"] for n, t in tiles.items()}
    hero = pick_hero(side, tiles, faces)
    hero_num = side["grid"][hero[0]][hero[1]]

    pool = [n for n in sorted(tiles) if tiles[n]["side"] >= W and n != hero_num and faces[n] >= 0.2]
    n_montage = len(MONTAGE_SECONDS)
    step = (len(pool) - 1) // (n_montage - 1)
    shift = (args.num * 7) % max(1, step)          # a different run of photos for each portrait's video
    picks = [pool[min(len(pool) - 1, shift + i * step)] for i in range(n_montage)]
    squares, sq_index = H.masters_at(W, picks + [hero_num])

    r0, r1 = hero[0] - PATCH_HALF[1], hero[0] + PATCH_HALF[1] + 1
    c0, c1 = hero[1] - PATCH_HALF[0], hero[1] + PATCH_HALF[0] + 1
    patch_nums = sorted({side["grid"][r][c] for r in range(r0, r1) for c in range(c0, c1)})
    pm, pindex = H.masters_at(PATCH_PX, patch_nums)
    patch = H.render_cells(side, pm, pindex, r0, r1, c0, c1)
    patches = {PATCH_PX: patch, PATCH_PX // 2: cv2.resize(patch, (patch.shape[1] // 2, patch.shape[0] // 2), interpolation=cv2.INTER_AREA)}
    cam = Camera(side, build_levels(args.num, args.variant), patches, hero)

    out = C.ROOT / "deliver" / f"Mosaic_{args.num}_reveal_{W}x{HGT}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{HGT}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0

    def emit(frame: np.ndarray) -> None:
        nonlocal count
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        count += 1

    for num, seconds in zip(picks, MONTAGE_SECONDS):
        n = round(seconds * FPS)
        for i in range(n):
            emit(photo_frame(squares[sq_index[num]], i / max(1, n - 1)))
    hero_sq = squares[sq_index[hero_num]]
    n = round(HERO_SECONDS * FPS)
    for i in range(n):
        emit(photo_frame(hero_sq, 0.0))
    first = cam.frame(0.0)
    still = photo_frame(hero_sq, 0.0)
    n = round(FADE_SECONDS * FPS)
    for i in range(n):
        a = (i + 1) / n
        emit(cv2.addWeighted(still, 1 - a, first, a, 0))
    n = round(ZOOM_SECONDS * FPS)
    for i in range(n):
        emit(cam.frame(smoother(i / (n - 1))))
    last = cam.frame(1.0)
    for _ in range(round(HOLD_SECONDS * FPS)):
        emit(last)
    ff.stdin.close()
    code = ff.wait()
    print(f"{out.name}: {count} frames, {count / FPS:.1f} s at {FPS} fps, {W}x{HGT}, ffmpeg exit {code}, {out.stat().st_size / 1e6:.1f} MB")
    print(f"hero tile: row {hero[0]}, col {hero[1]}, photo #{hero_num}; montage photos: {['#%d' % p for p in picks]}")
    return code


if __name__ == "__main__":
    sys.exit(main())
