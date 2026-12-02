"""The "zoom right in" picture: the chosen mosaic re-rendered with every tile at high resolution.

Same grid, same photo in every cell and same light tint as the approved variant; each tile
is cut again from the original photo at --tile pixels, so zooming in shows the real photo.

Usage: python -I deepzoom.py --variant 98 --tile 400
Writes deliver/Mosaic_deepzoom_<T>px_grid.jpg
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageCms  # noqa: E402

import hires as H  # noqa: E402
import mz_common as C  # noqa: E402

Image.MAX_IMAGE_PIXELS = None       # our own file is far above Pillow's default safety limit
DELIVER = C.ROOT / "deliver"
JPEG_MAX_SIDE = 65_500


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--tile", type=int, default=400)
    ap.add_argument("--num", type=int, required=True)
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()
    t0 = time.time()
    side = C.read_json(next(C.OUT.glob(f"mosaic_{args.num}_{args.variant}px_a??.json")))
    cols, rows = side["cols"], side["rows"]
    w, h = cols * args.tile, rows * args.tile
    if max(w, h) > JPEG_MAX_SIDE:
        raise SystemExit(f"{w} x {h} is beyond what a JPEG can hold")
    masters, index = H.masters_at(args.tile)
    upscaled = sum(1 for t in C.read_json(H.TILE_DIR / "tiles.json")["tiles"] if t["side"] < args.tile)
    img = H.render_cells(side, masters, index, 0, rows, 0, cols)
    np.save(C.WORK / "tiles" / f"deepzoom_{args.num}_{args.variant}_{args.tile}.npy", img)
    DELIVER.mkdir(parents=True, exist_ok=True)
    out = DELIVER / f"Mosaic_{args.num}_deepzoom_{args.variant}px_grid.jpg"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.fromarray(img).save(out, "JPEG", quality=args.quality, icc_profile=icc)
    with Image.open(out) as back:
        size = back.size
        probe = np.asarray(back.crop((0, 0, args.tile * 2, args.tile * 2)).convert("RGB"))
    err = float(np.abs(probe.astype(int) - img[:args.tile * 2, :args.tile * 2].astype(int)).mean())
    print(f"{out.name}: {size[0]} x {size[1]} px = {size[0] * size[1] / 1e6:.0f} megapixels, {out.stat().st_size / 1e6:.0f} MB, "
          f"{cols} x {rows} tiles of {args.tile} px, tint {side['alpha']}, tiles upscaled {upscaled}, "
          f"JPEG q{args.quality} mean error {err:.2f}/255 on a re-read sample, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
