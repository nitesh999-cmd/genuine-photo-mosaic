"""High-resolution tile masters and a tinted render at any tile size.

The same real photos, the same square crops (work/tiles/tiles.json) and the same tint rule
as the approved mosaic; only the pixel size of each tile changes.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import mosaic_core as M  # noqa: E402
import mz_common as C  # noqa: E402

TILE_DIR = C.WORK / "tiles"
PAPER = 255


def _cut(job: tuple[str, tuple[int, int, int, int], int]) -> np.ndarray:
    rel, box, px = job
    im = C.open_upright(C.RAW / rel).crop(box)
    return np.asarray(im.resize((px, px), Image.LANCZOS))


def masters_at(px: int, nums: list[int] | None = None, workers: int = 12) -> tuple[np.ndarray, dict[int, int]]:
    """(array of tiles at px, {photo number: index}). Cached on disk when all photos are requested."""
    tiles = C.read_json(TILE_DIR / "tiles.json")["tiles"]
    if nums is not None:
        wanted = set(nums)
        tiles = [t for t in tiles if t["num"] in wanted]
    index = {t["num"]: i for i, t in enumerate(tiles)}
    cache = TILE_DIR / f"masters_{px}.npy"
    if nums is None and cache.exists():
        return np.load(cache), index
    with Pool(workers) as pool:
        arr = np.stack(pool.map(_cut, [(t["rel"], tuple(t["box"]), px) for t in tiles], chunksize=4))
    if nums is None:
        np.save(cache, arr)
    return arr, index


def cell_means(side: dict) -> np.ndarray:
    """Mean Lab colour of the portrait under every cell, exactly as the build computed it."""
    portrait = np.asarray(Image.open(C.WORK / "portrait" / f"{side['portrait_num']}_prepared.png").convert("RGB"))
    g = side["portrait_grid_crop"]
    return M.cell_features(portrait[g[1]:g[3], g[0]:g[2]], side["cols"], side["rows"], side["k"]).mean(1)


def render_cells(side: dict, masters: np.ndarray, index: dict[int, int], r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """Tinted render of grid rows r0..r1 and columns c0..c1 (end-exclusive) at the masters' tile size."""
    px = masters.shape[1]
    means = cell_means(side)
    alpha, cols, grid = side["alpha"], side["cols"], side["grid"]
    out = np.full(((r1 - r0) * px, (c1 - c0) * px, 3), PAPER, np.uint8)
    lab_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for r in range(max(0, r0), min(side["rows"], r1)):
        for c in range(max(0, c0), min(cols, c1)):
            i = index[grid[r][c]]
            if i not in lab_cache:
                lab = M.to_lab(masters[i])
                lab_cache[i] = (lab, lab.reshape(-1, 3).mean(0))
            lab, mean = lab_cache[i]
            tile = M.lab_to_rgb(lab + alpha * (means[r * cols + c] - mean)) if alpha > 0 else masters[i]
            out[(r - r0) * px:(r - r0 + 1) * px, (c - c0) * px:(c - c0 + 1) * px] = tile
    return out
