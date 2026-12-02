# Genuine photo mosaic

A portrait of two people, built from several hundred of their own real photos.
Every pixel in the finished print comes from a real photo: nothing is generated, nothing is
retouched by AI, and no faded copy of the portrait is laid over the tiles.

The whole pipeline in this repository was written and run by **Claude Code (Claude Fable 5.2)**
in one working session, starting from a single handover prompt ([PROMPT.md](PROMPT.md)).
The human's part was three approvals and a few choices along the way.

This repository contains code and notes only. It contains no photos.

## What the session did

| Stage | What happened |
|---|---|
| Find | Ran two searches in the owner's Google Photos (signed-in browser): 1,330 and 771 results. |
| Collect | Downloaded all 733 still photos from the second search with Google Photos' own Download command, in three ZIPs (2.1 GB). Videos and auto-made collages were skipped. |
| Clean | No exact duplicates. Grouped burst shots by perceptual hash and capture time, dropped 153 frames, kept 580. |
| Check | Counted faces locally (count only, no identity). 396 photos showed exactly two clear faces; 184 were set aside on a "flagged" sheet. |
| Approve 1 | Numbered contact sheets and four portrait candidates. The owner approved the 396 and picked a portrait. |
| Approve 2 | The portrait was cropped to A2 shape and nothing else. Verified pixel-identical to a crop of the original. |
| Tiles | One square tile per photo, placed so both faces stay inside. 12 photos could not fit a square and were left out, leaving 384. |
| Build | Three A2 variants (4961 x 7016 px, 300 ppi) with 79, 98 and 120 px tiles. |
| Verify | Each output file was re-read and re-counted: size, margins, which photo sits in every cell, repeats, spacing, tint. |
| Decide | Three independent agent "judges" (across the room, up close, overall) looked at the same evidence. The 98 px variant won: 50 x 71 = 3,550 tiles of 8.3 mm. |
| Deliver | Print-ready TIFF and JPEG, a 20,000 x 28,400 px "zoom in" picture with every tile at 400 px, and a 20-second reveal video rendered locally with ffmpeg. |

Main build, from first command to exported print file: about an hour and a half, including the waits for approvals.

## The rules it worked under

- Real photos only. No generated images, no AI enhancement, no face alteration, no third-party image services.
- No identifying people from faces. The face detector only counts faces; the owner said who is who.
- In Google Photos: view, search, select and download. Nothing deleted, edited, archived or shared.
- Photos stay in one working folder outside any git repository.
- Stop for the owner's approval at three gates; otherwise keep going.
- Report only what was actually done, and check numbers against the output file before stating them.

## How the mosaic is made

1. **Describe the portrait.** Split it into a grid; each cell is described by k x k colour samples in CIE Lab.
2. **Describe each tile** the same way.
3. **Place tiles** to minimise the colour difference, under four constraints: every photo is used at least once,
   no photo exceeds a cap, the same photo is never within a few cells of itself (diagonals included), and
   uneven use is priced so repeats spread evenly. Cells over the two faces weigh three times as much.
4. **Tint lightly.** Each tile's average colour is moved a fraction of the way toward the portrait at that spot
   (0.25 in the final build, the lightest strength at which the colours still held). Nothing is blended on top.

In the final 98 px build every photo appears between 1 and 14 times (most 8 to 10), and the closest repeat of
any photo is 6 tiles away.

## What is in `scripts/`

| Script | Purpose |
|---|---|
| `fetch_zip.ps1` | Watches the Downloads folder for a new ZIP, moves it into the working folder and unzips it. |
| `inspect_files.py` | Reports file name, pixel size and camera EXIF. |
| `ingest.py` | Index of every photo: hash, size, EXIF time, perceptual hash, sharpness, face boxes (OpenCV YuNet). |
| `faces_rule.py` | The rule for "exactly two clear faces". |
| `catalog.py` | Duplicates, burst grouping, flags, stable numbering. |
| `sheets.py` | Numbered contact sheets and portrait candidates. |
| `cand_preview.py` | Candidates at A2 framing and at tile-grid resolution. |
| `portrait.py` | A2 crop of the chosen portrait, optional background-only blur that leaves the people byte-identical. |
| `tiles.py` | Square tile crops that keep both faces. |
| `mosaic_core.py`, `mosaic.py` | Matching, placement and rendering. |
| `verify.py` | Re-reads an output file and checks every claim about it. |
| `evidence.py` | Viewing-distance simulations and measurements for choosing a tile size. |
| `hires.py`, `deepzoom.py` | High-resolution tiles and the "zoom in" picture. |
| `export_print.py` | Print-ready TIFF and JPEG with an sRGB profile, plus a screen copy. |
| `video.py` | Reveal video: a run of single photos, then a pull-back from one tile to the whole portrait. |
| `final_checks.py` | Confirms the zoom picture is the same mosaic and the video has no jump. |
| `face_debug.py`, `calib_debug.py` | Views used to tune the face-count and sharpness thresholds. |

## Running it yourself

Free to use. You need Python 3.10 or newer (the build ran on 3.14) and, for the video, ffmpeg.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt        # macOS/Linux: .venv/bin/pip
```

1. Choose a working folder **outside this repository** and point `MOSAIC_ROOT` at it (default: `~/PhotoMosaic`).
2. Put your photos in `<MOSAIC_ROOT>/raw/` (sub-folders are fine).
3. Download the YuNet face detector (`face_detection_yunet_2023mar.onnx`) from the OpenCV model zoo into `<MOSAIC_ROOT>/models/`.
4. Run, in this order: `ingest.py`, `catalog.py`, `sheets.py`. Review the sheets.
5. Copy `work/catalog.json` to `work/catalog_FROZEN_approval1.json` (so the numbers never change), and save the photos
   you approve as `work/approved.json` in the form `{"photos": [{"num": 12}, {"num": 15}]}`.
6. `portrait.py --num N --blur 0`, then `tiles.py`, then
   `mosaic.py --num N --tile 98 --cols 50 --rows 71 --alpha 0.25 --k 5 --radius 5 --balance 4`.
7. `verify.py out/<file>.png`, then `export_print.py`, `deepzoom.py`, `video.py` as wanted.

These are the scripts as the session wrote them, lightly generalised. They assume photos of two people and an
A2 portrait sheet; other shapes need the grid arithmetic changed. The scripts were written on Windows.

## How the Google Photos step was done

This part is not scripted here, because it was the agent driving the owner's own signed-in browser:

- Typed each search and scrolled the result grid until it stopped growing, twice, counting unique item ids.
- Ticked still photos using the page's own checkboxes and used the page's own Download menu item.
- Compared the Downloads folder before and after, then moved each ZIP into the working folder.

Three things it had to learn on the way: item labels load lazily, so it waits for them before deciding what is a
video; a ticked box takes a second or two to report as ticked; and one photo appeared twice in the grid, so
ticking "every still" ticked it and then un-ticked it until duplicates were handled.

## Things that went wrong, and what was done

- **Lopsided use.** The first build used about a quarter of the photos only once or twice and put nearly a third at the cap.
  A balance term fixed it at almost no cost to the match.
- **A false claim caught by its own check.** A background blur was first described as leaving faces untouched;
  measuring showed the feathered edge had changed pixels inside the face boxes. The blur was rewritten so
  subject pixels are copied back unchanged, and the build now refuses to write the file otherwise.
- **Estimated timestamps.** Progress notes were stamped from a guess of elapsed time and drifted up to an hour.
  They were corrected from the clock and file times.
- **Not tested.** A real print, the video played in real time, and the 568-megapixel picture on a phone.

## Privacy

If you build one of these, the finished files contain hundreds of personal photos. A small still or a video is
reasonable to share; the print file and the zoom picture let anyone lift out individual photos.

## Licence

MIT. See [LICENSE](LICENSE).
