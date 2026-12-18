"""Native-mask metrics extracted from the V14 research evaluator."""
import numpy as np

class AuditBlock(RuntimeError):
    """An error code suitable for the notebook marker."""


def require(condition, code):
    if not condition:
        raise AuditBlock(code)


def scores(gt, mask):
    require(gt.shape == mask.shape and gt.dtype == mask.dtype == np.bool_, "mask_geometry_mismatch")
    a, b, inter = int(np.count_nonzero(gt)), int(np.count_nonzero(mask)), int(np.count_nonzero(gt & mask))
    return {"gt_pixels": a, "predicted_pixels": b, "intersection_pixels": inter,
            "fp_pixels": b - inter, "background_pixels": int(gt.size - a),
            "dice": 2 * inter / (a + b) if a + b else None,
            "iou": inter / (a + b - inter) if a + b else None}


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
