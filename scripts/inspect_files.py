"""Report name, size, pixel dimensions and camera EXIF for every file in a folder.
Usage: python -I inspect_files.py <folder>
Read-only. Self-contained (run with -I).
"""
import hashlib
import sys
from pathlib import Path

from PIL import Image, ExifTags, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

WANTED = ("Make", "Model", "DateTime", "Software", "Orientation")
EXIF_IFD = 0x8769
SUB_WANTED = {
    0x9003: "DateTimeOriginal",
    0xA002: "PixelXDimension",
    0xA003: "PixelYDimension",
    0x829D: "FNumber",
    0x8827: "ISO",
    0x920A: "FocalLength",
    0xA434: "LensModel",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> None:
    print(f"FILE {path.name}")
    print(f"  bytes        : {path.stat().st_size:,}")
    print(f"  sha256       : {sha256(path)[:16]}…")
    try:
        with Image.open(path) as im:
            raw_w, raw_h = im.size
            exif = im.getexif()
            orient = exif.get(0x0112, 1)
            upright = ImageOps.exif_transpose(im)
            w, h = upright.size
            print(f"  format       : {im.format}  mode {im.mode}")
            print(f"  stored pixels: {raw_w} x {raw_h}  (EXIF orientation {orient})")
            print(f"  upright      : {w} x {h}  = {w * h / 1e6:.1f} MP")
            names = {v: k for k, v in ExifTags.Base.__members__.items()} if False else None
            base = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            for key in WANTED:
                if key in base:
                    print(f"  {key:<13}: {base[key]}")
            sub = exif.get_ifd(EXIF_IFD)
            for tag, label in SUB_WANTED.items():
                if tag in sub:
                    print(f"  {label:<13}: {sub[tag]}")
            if not base and not sub:
                print("  EXIF         : none found")
    except Exception as exc:  # report, never hide
        print(f"  NOT AN IMAGE / unreadable: {type(exc).__name__}: {exc}")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    folder = Path(sys.argv[1])
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    print(f"{len(files)} file(s) in {folder}")
    for p in files:
        describe(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
