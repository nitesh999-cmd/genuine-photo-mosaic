"""Step 6 export of the chosen variant: print-ready A2 files and a screen copy.

  deliver/Mosaic_A2_print_<T>px.tif   lossless (LZW), sRGB profile embedded, 300 ppi tag
  deliver/Mosaic_A2_print_<T>px.jpg   quality 95, no chroma subsampling, sRGB profile, 300 ppi tag
  deliver/Mosaic_screen_<T>px.jpg     half size for screens and sharing

Pixels are copied from the verified build file; nothing is re-rendered or sharpened.
Usage: python -I export_print.py --variant 98
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageCms  # noqa: E402

import mz_common as C  # noqa: E402

Image.MAX_IMAGE_PIXELS = 250_000_000
DELIVER = C.ROOT / "deliver"
PPI = 300
A2_MM = (420, 594)


def srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def describe(path: Path) -> str:
    with Image.open(path) as im:
        dpi = im.info.get("dpi")
        icc = im.info.get("icc_profile")
        return (f"{path.name}: {im.format}, {im.size[0]} x {im.size[1]} px, {path.stat().st_size:,} bytes "
                f"({path.stat().st_size / 1e6:.1f} MB), ppi tag {tuple(round(float(v)) for v in dpi) if dpi else None}, "
                f"sRGB profile {'embedded' if icc else 'MISSING'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--num", type=int, required=True)
    args = ap.parse_args()
    src = next(C.OUT.glob(f"mosaic_{args.num}_{args.variant}px_a*.png"))
    DELIVER.mkdir(parents=True, exist_ok=True)
    icc = srgb_profile()
    img = Image.open(src).convert("RGB")
    tif = DELIVER / f"Mosaic_{args.num}_A2_print_{args.variant}px.tif"
    jpg = DELIVER / f"Mosaic_{args.num}_A2_print_{args.variant}px.jpg"
    scr = DELIVER / f"Mosaic_{args.num}_screen_{args.variant}px.jpg"
    img.save(tif, compression="tiff_lzw", dpi=(PPI, PPI), icc_profile=icc)
    img.save(jpg, "JPEG", quality=95, subsampling=0, dpi=(PPI, PPI), icc_profile=icc)
    half = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    half.save(scr, "JPEG", quality=90, dpi=(PPI // 2, PPI // 2), icc_profile=icc)
    same = bool((np.asarray(Image.open(tif).convert("RGB")) == np.asarray(img)).all())
    print(f"source build file: {src.name}")
    print("TIFF pixels identical to the verified build file:", same)
    for p in (tif, jpg, scr):
        print(describe(p))
    print(f"print size at the 300 ppi tag: {img.width / PPI * 25.4:.1f} x {img.height / PPI * 25.4:.1f} mm (A2 is {A2_MM[0]} x {A2_MM[1]} mm)")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
