"""Build one mosaic variant from the approved tiles and the approved portrait.

Usage:
  python -I mosaic.py --num 258 --tile 79 --cols 62 --rows 88 --alpha 0.3
  python -I mosaic.py ... --preview 16      (small untrimmed test render, for choosing the tint)

Only these things happen to a tile: square crop (tiles.py), Lanczos resize to the tile
size, and a uniform colour shift of strength `alpha` toward the portrait's colour at that
spot (0 = none, 1 = tile average equals the portrait). No texture, overlay or blending
with the portrait is drawn on top.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import mosaic_core as M  # noqa: E402
import mz_common as C  # noqa: E402

CANVAS = (4961, 7016)        # A2 at ~300 ppi
PPI = 300
PAPER = 255                  # margin colour (white)
TILE_DIR = C.WORK / "tiles"


def faces_on_grid(num: int, crop_box: tuple[int, int, int, int], grid_box: tuple[int, int, int, int]) -> list[tuple]:
    """The two face boxes as fractions of the portrait area the grid covers."""
    photo = next(p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"] if p["num"] == num)
    ox, oy = crop_box[0] + grid_box[0], crop_box[1] + grid_box[1]
    gw, gh = grid_box[2] - grid_box[0], grid_box[3] - grid_box[1]
    out = []
    for f in photo["main_faces"]:
        x0, y0 = f["x"] * photo["w"] - ox, f["y"] * photo["h"] - oy
        out.append((x0 / gw, y0 / gh, (x0 + f["w"] * photo["w"]) / gw, (y0 + f["h"] * photo["h"]) / gh))
    return out


def resized_tiles(masters: np.ndarray, px: int) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(m).resize((px, px), Image.LANCZOS)) for m in masters])


def render(grid: np.ndarray, tiles_px: np.ndarray, cell_mean_lab: np.ndarray, alpha: float, canvas: tuple[int, int], origin: tuple[int, int]) -> np.ndarray:
    rows, cols = grid.shape
    px = tiles_px.shape[1]
    lab = M.to_lab(tiles_px)                                  # (N, px, px, 3)
    tile_mean = lab.reshape(len(lab), -1, 3).mean(1)
    out = np.full((canvas[1], canvas[0], 3), PAPER, np.uint8)
    for r in range(rows):
        for c in range(cols):
            p = grid[r, c]
            if alpha > 0:
                shifted = lab[p] + alpha * (cell_mean_lab[r * cols + c] - tile_mean[p])
                tile = M.lab_to_rgb(shifted)
            else:
                tile = tiles_px[p]
            y, x = origin[1] + r * px, origin[0] + c * px
            out[y:y + px, x:x + px] = tile
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, required=True)
    ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("--cols", type=int, required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--radius", type=int, default=3)
    ap.add_argument("--cap-factor", type=float, default=2.0)
    ap.add_argument("--balance", type=float, default=0.0, help="price of uneven photo use (0 = best colour match only)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    meta = C.read_json(TILE_DIR / "tiles.json")
    masters = np.load(TILE_DIR / "masters.npy")
    nums = [t["num"] for t in meta["tiles"]]
    portrait = np.asarray(Image.open(C.WORK / "portrait" / f"{args.num}_prepared.png").convert("RGB"))
    gbox = M.grid_crop(portrait.shape[:2], args.cols, args.rows)
    target = portrait[gbox[1]:gbox[3], gbox[0]:gbox[2]]
    cells = M.cell_features(target, args.cols, args.rows, args.k)
    tiles = M.tile_features(masters, args.k)
    cost = M.cost_matrix(cells, tiles, args.alpha)
    # portrait crop box inside the original photo is recorded by portrait.py's rule (A2 crop); recompute it here
    from cand_preview import a2_crop_box
    photo = next(p for p in C.read_json(C.WORK / "catalog_FROZEN_approval1.json")["photos"] if p["num"] == args.num)
    crop_box = a2_crop_box(photo["w"], photo["h"], photo["main_faces"])
    weights = M.face_weights(args.cols, args.rows, faces_on_grid(args.num, crop_box, gbox))
    n_cells = args.cols * args.rows
    cap = int(np.ceil(args.cap_factor * n_cells / len(masters)))
    pl = M.place(cost, weights, args.cols, args.rows, cap, args.radius, args.seed, balance=args.balance)
    usage = Counter(int(p) for p in pl.grid.reshape(-1))
    counts = sorted(usage.values())
    shape = f"once {sum(1 for v in counts if v == 1)}, quartiles {counts[len(counts) // 4]}/{counts[len(counts) // 2]}/{counts[3 * len(counts) // 4]}, at cap {sum(1 for v in counts if v >= cap)}"
    plain_cost = float(cost[np.arange(n_cells), pl.grid.reshape(-1)].mean())
    min_d = pl.min_same_photo_distance()
    assert len(usage) == len(masters), "a photo was not used"
    assert min_d > args.radius, "same photo placed too close to itself"

    px = args.preview or args.tile
    if args.preview:
        canvas, origin = (args.cols * px, args.rows * px), (0, 0)
    else:
        canvas = CANVAS
        origin = ((CANVAS[0] - args.cols * px) // 2, (CANVAS[1] - args.rows * px) // 2)
    img = render(pl.grid, resized_tiles(masters, px), cells.mean(1), args.alpha, canvas, origin)
    tag = f"{args.num}_{args.tile}px_a{int(round(args.alpha * 100)):02d}"
    if args.preview:
        out = C.WORK / "preview" / f"prev_{tag}_b{int(round(args.balance * 100)):03d}.png"
    else:
        out = C.OUT / f"mosaic_{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out, dpi=(PPI, PPI))
    side = {
        "portrait_num": args.num, "file": out.name, "canvas_px": list(canvas), "ppi": PPI, "tile_px": px, "cols": args.cols, "rows": args.rows,
        "tiles_total": n_cells, "origin_px": list(origin),
        "margins_px": {"left": origin[0], "right": canvas[0] - origin[0] - args.cols * px, "top": origin[1], "bottom": canvas[1] - origin[1] - args.rows * px},
        "alpha": args.alpha, "k": args.k, "radius": args.radius, "cap": cap, "balance": args.balance, "seed": args.seed, "photos_used": len(usage),
        "max_uses": max(usage.values()), "min_uses": min(usage.values()), "mean_uses": round(n_cells / len(usage), 2),
        "min_same_photo_distance_cells": min_d, "cap_relaxed_cells": pl.relaxed, "weighted_cost": round(pl.total(), 1),
        "portrait_grid_crop": list(gbox), "grid": [[nums[p] for p in row] for row in pl.grid.tolist()],
    }
    C.write_json(out.with_suffix(".json"), side)
    print(f"{out.name}: {canvas[0]}x{canvas[1]}, {args.cols}x{args.rows}={n_cells} tiles of {px}px, margins {side['margins_px']}, alpha {args.alpha}, "
          f"photos {len(usage)}, uses min/mean/max {side['min_uses']}/{side['mean_uses']}/{side['max_uses']} (cap {cap}), "
          f"[{shape}], closest repeat {min_d} cells, cap relaxed {pl.relaxed}, mean cell cost {plain_cost:.0f}, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
