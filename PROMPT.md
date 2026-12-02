# The handover prompt

This is the one message the session started from. It was written across a few earlier planning chats and pasted
as the first message into Claude Code. Names are replaced with placeholders; nothing else is changed.

---

HANDOVER — paste this whole block as your first message

Continue my genuine photo mosaic of me, [MY NAME], and my partner, [PARTNER NAME] (also called [PARTNER NICKNAME]). Use this computer's signed-in browser tools for Google Photos (https://photos.google.com/) and local image-processing code for everything else.

GOAL
A realistic, romantic portrait of the two of us close together, built from tiny real photos that each show BOTH of us. From a distance the portrait must be clear; up close the individual memories must be recognisable.

FIRST: CHECK ACCESS
Check which browser tools you have (the Claude Desktop built-in browser, or Claude in Chrome). Open photos.google.com in a new tab. If it is not signed in, stop and ask me to sign in myself; never type or handle my password. If you have no browser tool at all, say so and stop.

GROUND RULES (apply throughout)
- Use only real photos from my library. No generated images, no AI enhancement or re-rendering, no facial alteration, no third-party image services, and no ghosted portrait overlay on the mosaic.
- Do not identify people from faces yourself. Use Google Photos' existing name labels and search only. Search results are clues, not proof of identity or that both of us appear. Nothing is approved until I approve it.
- In my Google account you may view, search, select and download. You may not delete, edit, archive, share, change settings, or open anything outside Google Photos. Ask me before creating an album.
- Keep all working files in one new folder on this computer, outside any git repository and outside any media-memory folder. Tell me its path. Do not commit, embed or index the photos.
- Browser downloads may land in a separate managed download location. Check whether those copies can actually be deleted before promising cleanup, and tell me the result.
- State only what you actually did. Name the exact searches you ran; do not claim you searched my whole library.
- Stop at the three gates marked APPROVAL. Otherwise keep working without asking.

STEP 1. FIND AND TEST
1. In Google Photos search, run these two queries and report how many results each returns:
   a) [PARTNER NICKNAME]
   b) [MY NAME] and [PARTNER NICKNAME]
2. Download test before collecting everything: select three still photos from query (b) and use Google Photos' own Download command, not screenshots or thumbnail saves. Start the browser's download listener before clicking Download, then use the exact file path it returns.
3. Unzip and report each file's name, pixel dimensions and camera EXIF. Say whether they are full resolution. Byte-for-byte originality cannot be verified; say so.
4. If the test passes, collect the candidate stills from query (b) in batches the same way. Skip videos. Convert HEIC files. Report how many files you received and how many were usable.
If the site or the browser tool blocks a step, stop after two or three attempts and tell me what you tried.

STEP 2. CONFIRM THE PHOTO SET (APPROVAL 1)
- Remove exact duplicates (file hash). Group near-duplicates and burst shots (perceptual hash), keep the largest and sharpest of each group, and list what you dropped.
- Flag photos that are small, soft, or where a local face COUNT does not find exactly two clear faces. Face counting is a mechanical check only; do not match faces to names.
- Show numbered contact sheets of the proposed set, with flagged photos on a separate sheet. I will reply with numbers to remove or restore. Anything uncertain stays out until I confirm it.
- Show four numbered candidates for the main portrait, chosen on sharpness and face size only. I will pick one and tell you which person is me and which is [PARTNER NAME].

STEP 3. PREPARE THE MAIN PORTRAIT (APPROVAL 2)
- Base it on the real photo I chose. Allowed edits: crop, straighten, exposure, contrast, colour balance, and background simplification or blur. List every edit.
- Do not alter faces: no reshaping, smoothing, beautification, face replacement or changed expressions. Keep our real features, skin tones, ages and proportions.
- If the photo is too small, soft or awkwardly posed for A2, say so and suggest alternatives from the approved set rather than inventing detail.
- Show the prepared portrait beside the untouched original and wait for my approval.

STEP 4. BUILD THE MOSAIC
Output: A2 portrait, 420 x 594 mm, 4961 x 7016 pixels at about 300 ppi, plus a smaller screen version.
Grid options already worked out (whole tiles, centred margins):
- 80 px tile (6.8 mm): 62 x 87 = 5,394 tiles, margins 0/1 px left/right, 28/28 px top/bottom
- 80 px tile (6.8 mm): 61 x 87 = 5,307 tiles, margins 40/41 px left/right, 28/28 px top/bottom
- 79 px tile (6.7 mm): 62 x 88 = 5,456 tiles, margins 31/32 px left/right, 32/32 px top/bottom (even border; suggested starting point)
- 120 px tile (10.2 mm): 41 x 58 = 2,378 tiles, margins 20/21 px left/right, 28/28 px top/bottom
Confirm the grid and margins before assembly. Then:
- Assemble approved photos as tiles with local code. No simulated mosaic texture and no invented miniature photos.
- Crop each tile around both people so neither is cut out. If a photo cannot fit a square tile without cutting one of us, flag it instead of forcing the crop.
- Place tiles by matching colour and brightness to that part of the portrait. Use every approved photo at least once where possible, spread repeats evenly, and never place the same photo next to itself.
- Tinting tiles toward the portrait is allowed; keep it as light as possible and report the strength.
- Build two or three variants, including one at about 80 px tiles and one at about 120 px tiles, and explain the difference in one line each. At under 7 mm per tile the faces inside each tile are only 1 to 2 mm on paper, so the larger-tile variant matters for readability.

STEP 5. VERIFY AND SHOW (APPROVAL 3)
For each variant show the full mosaic, a reduced view as from a distance, and at least three full-resolution close-ups including one over our faces. Report:
- number of approved photos used, and any left out and why
- total tiles, grid, tile size in pixels and millimetres, and margins
- the most times any single photo is repeated, and the average
- tint strength and any other adjustment applied to tiles
- final pixel dimensions and print resolution
Check these numbers against the actual output file before reporting them. I will pick a variant or ask for changes.

STEP 6. DELIVER
Export the chosen variant as a print-ready A2 file and a screen copy. State format, dimensions, file size and location for each. Close the tabs you opened. Offer to delete working copies, and say plainly which copies you cannot delete and what you could not verify.

STATUS FROM EARLIER SESSIONS
Project and goal: as above.
Current status: Planning complete. No photos collected or approved in the Claude sessions. Nothing built.
Completed and changed: Prompt and rules agreed. A2 grid options calculated. An ingest and contact-sheet script was written in a cloud session and tested on synthetic images only; I may attach it as ingest.py, otherwise write your own to the Step 2 spec.
Verified results and evidence: A Claude cloud session had no signed-in browser and could not reach photos.google.com. Reported by me from a ChatGPT session, not checked by Claude: both searches above returned results, and a three-photo test download gave a ZIP of 4000 x 3000 JPEGs with Galaxy S25 Ultra EXIF; ChatGPT's managed download copy was read-only and could not be deleted.
Unverified claims, risks and blockers: Whether this computer's browser tool is signed in and can run Google Photos' Download command. Whether Python with Pillow, HEIC support, a perceptual-hash library and a face detector are available locally; install what is missing. The face-count model could not be downloaded in the cloud session.
External actions, spending and side effects: None by Claude so far. This session will download photos from Google Photos to this computer.
Existing authorisation and boundaries: Full workflow authorised within the ground rules. No album creation without asking. No printing order, purchase, sharing or sending.
Decision or approval needed: Approval 1 (photo set, identities, main portrait), Approval 2 (prepared portrait), Approval 3 (final variant).
Recommended next action: Run the access check, then Step 1.
