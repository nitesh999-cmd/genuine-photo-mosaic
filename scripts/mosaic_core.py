"""Matching and placement for the photo mosaic (no rendering here).

Every tile is one real photo. A cell of the portrait is described by k x k colour
samples (CIE Lab); a tile by the same k x k samples of the photo. Placement minimises
the colour difference between cell and tile as it will look after the light tint.

Constraints enforced:  every photo used at least once, no photo more than `cap` times,
and the same photo never within `radius` cells of itself (in any direction, diagonals
included), which also spreads repeats across the sheet.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

FACE_WEIGHT = 3.0   # cells over the two faces matter more than background cells


def to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """uint8 RGB (..., 3) -> float32 Lab, same leading shape."""
    flat = (rgb_u8.reshape(-1, 1, 3).astype(np.float32)) / 255.0
    return cv2.cvtColor(flat, cv2.COLOR_RGB2Lab).reshape(rgb_u8.shape).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """float32 Lab (H, W, 3) -> uint8 RGB."""
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def grid_crop(shape: tuple[int, int], cols: int, rows: int) -> tuple[int, int, int, int]:
    """Centre crop (x0, y0, x1, y1) of the portrait to the exact cols:rows shape."""
    h, w = shape
    want = cols / rows
    if w / h > want:
        nw = int(round(h * want))
        x0 = (w - nw) // 2
        return x0, 0, x0 + nw, h
    nh = int(round(w / want))
    y0 = (h - nh) // 2
    return 0, y0, w, y0 + nh


def cell_features(portrait: np.ndarray, cols: int, rows: int, k: int) -> np.ndarray:
    """(rows*cols, k*k, 3) Lab samples of the portrait, row-major."""
    small = cv2.resize(portrait, (cols * k, rows * k), interpolation=cv2.INTER_AREA)
    lab = to_lab(small)
    return lab.reshape(rows, k, cols, k, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, k * k, 3)


def tile_features(masters: np.ndarray, k: int) -> np.ndarray:
    """(N, k*k, 3) Lab samples of each tile photo."""
    small = np.stack([cv2.resize(m, (k, k), interpolation=cv2.INTER_AREA) for m in masters])
    return to_lab(small).reshape(len(masters), k * k, 3)


def cost_matrix(cells: np.ndarray, tiles: np.ndarray, alpha: float) -> np.ndarray:
    """Squared Lab distance cell vs tile after the tile's mean colour moves `alpha` of the way to the cell's."""
    c = cells.reshape(len(cells), -1).astype(np.float64)
    t = tiles.reshape(len(tiles), -1).astype(np.float64)
    d = (c ** 2).sum(1)[:, None] + (t ** 2).sum(1)[None, :] - 2.0 * c @ t.T
    cm, tm = cells.mean(1).astype(np.float64), tiles.mean(1).astype(np.float64)
    m = ((cm[:, None, :] - tm[None, :, :]) ** 2).sum(2)
    return np.maximum(d - (2 * alpha - alpha ** 2) * cells.shape[1] * m, 0.0)


def face_weights(cols: int, rows: int, faces: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Per-cell weight; `faces` are (x0, y0, x1, y1) as fractions of the portrait grid."""
    w = np.ones((rows, cols))
    for x0, y0, x1, y1 in faces:
        w[max(0, int(y0 * rows)):min(rows, int(np.ceil(y1 * rows))), max(0, int(x0 * cols)):min(cols, int(np.ceil(x1 * cols)))] = FACE_WEIGHT
    return w.reshape(-1)


class Placement:
    def __init__(self, wcost: np.ndarray, cols: int, rows: int, cap: int, radius: int, rng: np.random.Generator, mu: float = 0.0):
        self.w, self.cols, self.rows, self.cap, self.radius, self.rng = wcost, cols, rows, cap, radius, rng
        self.mu = mu    # price of uneven use: total objective = sum(cost) + mu * sum((uses - average)^2)
        self.grid = -np.ones((rows, cols), dtype=np.int64)
        self.usage = np.zeros(wcost.shape[1], dtype=np.int64)
        self.relaxed = 0

    def near(self, cell: int, skip: int = -1) -> np.ndarray:
        """Photo ids already placed within `radius` of `cell` (ignoring the cell itself and `skip`)."""
        r, c = divmod(cell, self.cols)
        r0, c0 = max(0, r - self.radius), max(0, c - self.radius)
        win = self.grid[r0:r + self.radius + 1, c0:c + self.radius + 1].copy()
        win[r - r0, c - c0] = -1
        if skip >= 0:
            sr, sc = divmod(skip, self.cols)
            if abs(sr - r) <= self.radius and abs(sc - c) <= self.radius:
                win[sr - r0, sc - c0] = -1
        return win[win >= 0]

    def put(self, cell: int, photo: int) -> None:
        old = self.grid.flat[cell]
        if old >= 0:
            self.usage[old] -= 1
        self.grid.flat[cell] = photo
        self.usage[photo] += 1

    def best_for(self, cell: int) -> int:
        cand = self.w[cell] + 2.0 * self.mu * self.usage     # marginal price of one more use
        cand[self.near(cell)] = np.inf
        capped = cand.copy()
        capped[self.usage >= self.cap] = np.inf
        if np.isfinite(capped.min()):
            return int(capped.argmin())
        self.relaxed += 1           # only if every allowed photo is at its cap
        return int(cand.argmin())

    def seed_each_photo_once(self) -> None:
        photos, cells = linear_sum_assignment(self.w.T)
        for p, cell in zip(photos, cells):
            self.put(int(cell), int(p))

    def fill(self, order: np.ndarray) -> None:
        for cell in order:
            if self.grid.flat[cell] < 0:
                self.put(int(cell), self.best_for(int(cell)))

    def improve_by_replacing(self) -> int:
        changed = 0
        for cell in self.rng.permutation(self.rows * self.cols):
            cur = int(self.grid.flat[cell])
            if self.usage[cur] <= 1:
                continue
            # change in objective if this cell switched from `cur` to photo p
            delta = self.w[cell] - self.w[cell, cur] + 2.0 * self.mu * (self.usage - self.usage[cur] + 1)
            delta[self.near(int(cell))] = np.inf
            delta[self.usage >= self.cap] = np.inf
            delta[cur] = 0.0
            best = int(delta.argmin())
            if delta[best] < -1e-9:
                self.put(int(cell), best)
                changed += 1
        return changed

    def improve_by_swapping(self, attempts: int) -> int:
        n, done = self.rows * self.cols, 0
        pairs = self.rng.integers(0, n, size=(attempts, 2))
        flat = self.grid.reshape(-1)
        for a, b in pairs:
            pa, pb = int(flat[a]), int(flat[b])
            if pa == pb:
                continue
            gain = self.w[a, pa] + self.w[b, pb] - self.w[a, pb] - self.w[b, pa]
            if gain <= 1e-9:
                continue
            if pb in self.near(int(a), skip=int(b)) or pa in self.near(int(b), skip=int(a)):
                continue
            flat[a], flat[b] = pb, pa
            done += 1
        return done

    def total(self) -> float:
        flat = self.grid.reshape(-1)
        return float(self.w[np.arange(len(flat)), flat].sum())

    def min_same_photo_distance(self) -> int:
        """Smallest Chebyshev distance between two cells holding the same photo."""
        best = 10 ** 9
        pos: dict[int, list[tuple[int, int]]] = {}
        for idx, p in enumerate(self.grid.reshape(-1)):
            pos.setdefault(int(p), []).append(divmod(idx, self.cols))
        for cells in pos.values():
            arr = np.array(cells)
            if len(arr) < 2:
                continue
            d = np.abs(arr[:, None, :] - arr[None, :, :]).max(2)
            d[np.arange(len(arr)), np.arange(len(arr))] = 10 ** 9
            best = min(best, int(d.min()))
        return best


def place(cost: np.ndarray, weights: np.ndarray, cols: int, rows: int, cap: int, radius: int, seed: int,
          balance: float = 0.0, swap_attempts: int = 600_000) -> Placement:
    """`balance` prices uneven use: a gap of one average use-count costs `balance` typical best-match costs."""
    rng = np.random.default_rng(seed)
    wcost = cost * weights[:, None]
    average = rows * cols / cost.shape[1]
    mu = balance * float(np.median(wcost.min(1))) / (2.0 * average)
    pl = Placement(wcost, cols, rows, cap, radius, rng, mu)
    pl.seed_each_photo_once()
    order = np.lexsort((rng.random(rows * cols), -weights))   # face cells first, then random
    pl.fill(order)
    for _ in range(4):
        pl.improve_by_swapping(swap_attempts // 4)
        pl.improve_by_replacing()
    return pl
