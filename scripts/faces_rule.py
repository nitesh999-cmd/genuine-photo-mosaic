"""The mechanical rule for "exactly two clear faces". Counting only; no identity.

A detection is CLEAR when the detector is confident and the face is not tiny.
A clear face is MAIN when it is not much smaller than the largest clear face
(this is what separates the people the photo is of from a crowd behind them).
"""
from __future__ import annotations

CLEAR_SCORE = 0.70          # detector confidence (sunglasses / tilted faces score ~0.7)
CLEAR_MIN_FRAC = 0.05       # face height as a fraction of the photo's short side
MAIN_REL_HEIGHT = 0.40      # face height relative to the largest clear face


def face_px_height(face: dict, img_h: int) -> float:
    return face["h"] * img_h


def clear_faces(faces: list[dict], img_w: int, img_h: int) -> list[dict]:
    short = min(img_w, img_h)
    return [f for f in faces if f["score"] >= CLEAR_SCORE and face_px_height(f, img_h) >= CLEAR_MIN_FRAC * short]


def main_faces(faces: list[dict], img_w: int, img_h: int) -> list[dict]:
    clear = clear_faces(faces, img_w, img_h)
    if not clear:
        return []
    tallest = max(face_px_height(f, img_h) for f in clear)
    return [f for f in clear if face_px_height(f, img_h) >= MAIN_REL_HEIGHT * tallest]
