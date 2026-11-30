"""Leakage-safe splits.

The unit that must not cross train/val/test differs by dataset:

* AutoFish: the *group* (each fish appears 40 times inside one group). The official test groups
  (10, 14, 20, 21, 22) and the paper's validation groups (1, 6, 11, 17, 25) are used, so results
  are comparable with the published baselines.
* DeepFish (Sci. Data 2022): the capture *date*, so trays photographed on the same day stay together.
* Large-Scale Fish Dataset: images are augmented copies (flips, rotations) of fewer originals,
  so a random split leaks. Near-duplicates are grouped with a rotation/flip-invariant difference
  hash and union-find, then whole groups are split.
* Field pilot: the *fish id*.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

AUTOFISH_TEST_GROUPS = {10, 14, 20, 21, 22}
AUTOFISH_VAL_GROUPS = {1, 6, 11, 17, 25}


def assign_group_splits(groups: Iterable[str], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42,
                        weights: dict[str, int] | None = None) -> dict[str, str]:
    """Deterministically assign whole groups to splits, balancing by ``weights`` (e.g. #images)."""
    groups = sorted(set(map(str, groups)))
    weights = weights or {g: 1 for g in groups}
    # order by a seeded hash so the assignment does not depend on input order
    order = sorted(groups, key=lambda g: hashlib.sha1(f"{seed}:{g}".encode()).hexdigest())
    total = float(sum(weights.get(g, 1) for g in groups))
    out, acc_test, acc_val = {}, 0.0, 0.0
    for g in order:
        w = weights.get(g, 1)
        if acc_test < test_frac * total:
            out[g] = "test"
            acc_test += w
        elif acc_val < val_frac * total:
            out[g] = "val"
            acc_val += w
        else:
            out[g] = "train"
    return out


def autofish_split(group_number: int) -> str:
    if group_number in AUTOFISH_TEST_GROUPS:
        return "test"
    if group_number in AUTOFISH_VAL_GROUPS:
        return "val"
    return "train"


# --------------------------------------------------------------------------------------------
# Near-duplicate grouping
# --------------------------------------------------------------------------------------------


def dhash64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return int(np.packbits(bits).view(">u8")[0])


def invariant_dhash(image: np.ndarray) -> int:
    """Minimum dHash over the 8 flips/rotations by multiples of 90 degrees."""
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variants = []
    for k in range(4):
        r = np.rot90(g, k)
        variants.append(dhash64(np.ascontiguousarray(r)))
        variants.append(dhash64(np.ascontiguousarray(r[:, ::-1])))
    return min(variants)


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(*x.shape, 8)  # pragma: no cover
    return np.unpackbits(b, axis=-1).sum(-1)


def near_duplicate_groups(hashes: Sequence[int], max_distance: int = 6, chunk: int = 512) -> list[int]:
    """Union-find over pairs whose 64-bit hashes differ in at most ``max_distance`` bits."""
    h = np.array([int(v) & 0xFFFFFFFFFFFFFFFF for v in hashes], dtype=np.uint64)
    n = len(h)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s in range(0, n, chunk):
        block = h[s:s + chunk]
        d = _popcount64(block[:, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= max_distance)
        for i, j in zip(ii + s, jj):
            if j <= i:
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    return [int(find(i)) for i in range(n)]
