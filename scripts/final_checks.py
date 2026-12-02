"""Two closing checks on the deliverables.

1. The deep-zoom picture is the same mosaic as the verified 98 px build: shrink it to the
   build's tile size and compare cell by cell.
2. The video's pull-back has no jump: frame-to-frame change across the zoom section.

Usage: python -I final_checks.py <portrait num> <variant>
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import mz_common as C  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
FPS = 30
ZOOM_START_S, ZOOM_END_S = 5.8, 17.8     # montage 4.4 + hero 0.9 + fade 0.5, then 12 s of zoom
SMALL = (135, 240)


def same_mosaic(num: int, variant: int, deepzoom: Path) -> None:
    side = C.read_json(next(C.OUT.glob(f"mosaic_{num}_{variant}px_a??.json")))
    build = np.asarray(Image.open(next(C.OUT.glob(f"mosaic_{num}_{variant}px_a*.png"))).convert("RGB"))
    px, cols, rows = side["tile_px"], side["cols"], side["rows"]
    ox, oy = side["origin_px"]
    area = build[oy:oy + rows * px, ox:ox + cols * px]
    big = np.asarray(Image.open(deepzoom).convert("RGB"))
    small = cv2.resize(big, (cols * px, rows * px), interpolation=cv2.INTER_AREA)
    g1 = area.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    g2 = small.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    corrs, mean_gap = [], []
    for r in range(rows):
        for c in range(cols):
            a = g1[r * px:(r + 1) * px, c * px:(c + 1) * px]
            b = g2[r * px:(r + 1) * px, c * px:(c + 1) * px]
            a0, b0 = a - a.mean(), b - b.mean()
            den = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
            corrs.append(float((a0 * b0).sum() / den) if den else 1.0)
            ca = area[r * px:(r + 1) * px, c * px:(c + 1) * px].reshape(-1, 3).mean(0)
            cb = small[r * px:(r + 1) * px, c * px:(c + 1) * px].reshape(-1, 3).mean(0)
            mean_gap.append(float(np.abs(ca - cb).max()))
    corrs = np.array(corrs)
    print(f"deep-zoom vs verified {variant} px build: {len(corrs)} cells compared; cells with correlation > 0.95: {(corrs > 0.95).sum()}; "
          f"lowest {corrs.min():.4f}; median {np.median(corrs):.4f}; largest difference in a cell's average colour {max(mean_gap):.1f}/255; "
          f"whole-image mean abs difference {np.abs(area.astype(int) - small.astype(int)).mean():.2f}/255")


def video_continuity(video: Path) -> None:
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"scale={SMALL[0]}:{SMALL[1]}", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, SMALL[1], SMALL[0]).astype(np.float32)
    diffs = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2))
    a, b = int(ZOOM_START_S * FPS), int(ZOOM_END_S * FPS)
    z = diffs[a:b - 1]
    ratio = z[1:-1] / np.maximum(1e-3, (z[:-2] + z[2:]) / 2)      # each step against its neighbours
    worst = int(ratio.argmax())
    print(f"video: {len(frames)} frames decoded; zoom section frames {a}..{b}: step change min/median/max {z.min():.2f}/{np.median(z):.2f}/{z.max():.2f} (of 255); "
          f"largest step relative to its neighbours x{ratio.max():.2f} at frame {a + worst + 1} (t={(a + worst + 1) / FPS:.2f}s); steps over x1.5: {(ratio > 1.5).sum()}")
    hold = diffs[b + 2:]
    print(f"final hold: max frame-to-frame change {hold.max():.3f} (should be ~0)")


def main() -> int:
    num, variant = int(sys.argv[1]), int(sys.argv[2])
    deliver = C.ROOT / "deliver"
    same_mosaic(num, variant, deliver / f"Mosaic_{num}_deepzoom_{variant}px_grid.jpg")
    video_continuity(deliver / f"Mosaic_{num}_reveal_1080x1920.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
