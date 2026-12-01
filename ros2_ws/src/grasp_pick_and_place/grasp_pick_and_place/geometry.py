import numpy as np

# Shape primitives live in `perception`; re-exported so existing imports keep working.
from perception.shape import fit_box, is_dome, is_round, top_slice  # noqa: F401


def body_footprint(points, yaw, fraction):
    """Body xy footprint from the top slice, the only slice a single camera sees in full
    (side slices show only the near face). Returns (centre_xy, size_xy) or None."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    top = top_slice(points, fraction)
    if len(top) < 3:
        return None
    local = top[:, :2] @ rot
    low, high = local.min(axis=0), local.max(axis=0)
    return rot @ ((low + high) / 2.0), high - low


def support_below(planes, points, tol):
    """Highest plane z at or below the cloud's lowest point + tol; None if none qualifies."""
    limit = points[:, 2].min() + tol
    below = [z for z in planes if z <= limit]
    return max(below) if below else None


def is_similar(a, b, max_dist=0.01, max_angle=0.1):
    cos = np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return np.linalg.norm(a[:3, 3] - b[:3, 3]) < max_dist and np.arccos(cos) < max_angle


def longest_run(flags):
    """(first, last) indices of the longest run of True values, or None."""
    best, start = None, None
    for k, ok in enumerate(list(flags) + [False]):
        if ok and start is None:
            start = k
        elif not ok and start is not None:
            if best is None or k - 1 - start > best[1] - best[0]:
                best = (start, k - 1)
            start = None
    return best