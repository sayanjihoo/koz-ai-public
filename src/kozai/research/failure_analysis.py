"""Deterministic native-mask diagnostics for the V14.5 development study."""
from collections import Counter
from math import hypot
from statistics import median

import numpy as np
from scipy import ndimage

from kozai.research.metrics import bbox, require, scores

EIGHT = np.ones((3, 3), dtype=bool)
FOUR = ndimage.generate_binary_structure(2, 1)
IOU_BINS = (0, .10, .25, .50, .75, 1)
AREA_RATIO_BINS = (0, .5, 1, 2, 4, 10)


def mask_inputs(gt, pred, valid=None):
    require(gt.ndim == 2 and gt.size and gt.shape == pred.shape and gt.dtype == pred.dtype == np.bool_,
            "invalid_native_binary_pair")
    if valid is None:
        return gt, pred
    require(valid.shape == gt.shape and valid.dtype == np.bool_, "invalid_void_mask")
    return gt & valid, pred & valid


def border(x0, y0, x1, y1, shape):
    h, w = shape
    return x0 == 0 or x1 == w or y0 == 0 or y1 == h


def component_geometry(mask, labels, opposite, origin, shape, diagonal):
    parts = []
    distance = indices = None
    if mask.any() and opposite.any():
        distance, indices = ndimage.distance_transform_edt(opposite == 0, return_indices=True)
    dx, dy = origin
    for component, where in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = where
        local = labels[where] == component
        yy, xx = np.nonzero(local)
        x0, y0, x1, y1 = xs.start + dx, ys.start + dy, xs.stop + dx, ys.stop + dy
        nearest_id = gap = None
        if distance is not None:
            values = distance[where][local]
            first = int(values.argmin())
            y, x = int(yy[first] + ys.start), int(xx[first] + xs.start)
            nearest_id = int(opposite[tuple(indices[:, y, x])])
            gap = float(values[first])
        holes = ndimage.binary_fill_holes(local, structure=FOUR) & ~local
        parts.append({"component": component, "pixels": len(yy), "bbox_xyxy_exclusive": [x0, y0, x1, y1],
                      "centroid_xy": [float(xx.mean() + x0), float(yy.mean() + y0)],
                      "border": border(x0, y0, x1, y1, shape),
                      "overlap_pixels": int(np.count_nonzero(local & (opposite[where] > 0))),
                      "holes": int(ndimage.label(holes, structure=FOUR)[1]),
                      "hole_pixels": int(holes.sum()), "nearest_opposite_component": nearest_id,
                      "nearest_gap_px": gap, "nearest_gap_diagonal_fraction": None if gap is None else gap / diagonal})
    return parts


def components(gt, pred):
    shape = gt.shape
    h, w = shape
    diagonal = hypot(w, h)
    bound = bbox(gt | pred)
    empty = {"parts": [], "dominant_component": None, "centroid_xy": None, "nearest_gap_px": None,
             "nearest_gap_diagonal_fraction": None, "nearest_component": None, "border": False,
             "substantial_components": 0}
    if bound is None:
        return empty.copy(), empty.copy()
    x0, y0, x1, y1 = bound
    union = np.s_[y0:y1, x0:x1]
    a, b = gt[union], pred[union]
    gt_labels, _ = ndimage.label(a, structure=EIGHT)
    pred_labels, _ = ndimage.label(b, structure=EIGHT)

    def summarize(mask, labels, opposite):
        parts = component_geometry(mask, labels, opposite, (x0, y0), shape, diagonal)
        if not parts:
            return empty.copy()
        total = sum(c["pixels"] for c in parts)
        dominant = max(parts, key=lambda c: c["pixels"])
        nearest = min(parts, key=lambda c: c["nearest_gap_px"]) if parts[0]["nearest_gap_px"] is not None else None
        centroid = [sum(c["centroid_xy"][d] * c["pixels"] for c in parts) / total for d in (0, 1)]
        return {"parts": parts, "dominant_component": dominant["component"], "centroid_xy": centroid,
                "nearest_component": None if nearest is None else nearest["component"],
                "nearest_gap_px": None if nearest is None else nearest["nearest_gap_px"],
                "nearest_gap_diagonal_fraction": None if nearest is None else nearest["nearest_gap_diagonal_fraction"],
                "border": any(c["border"] for c in parts),
                "substantial_components": sum(c["pixels"] >= max(4, .05 * total) for c in parts)}

    return summarize(a, gt_labels, pred_labels), summarize(b, pred_labels, gt_labels)


def classify(gt_area, prediction_area, tp, iou, substantial, warning=False):
    tags = []
    if warning:
        tags.append("geometry_or_annotation_review")
    if prediction_area and substantial >= 2:
        tags.append("fragmented")
    if gt_area and prediction_area > 2 * gt_area:
        tags.append("excessive_area")
    if not gt_area:
        return ("negative_foreground" if prediction_area else "negative_blank"), tags
    if not prediction_area:
        return "blank_prediction", tags
    if not tp:
        return "off_target", tags
    if iou < .50:
        tags.append("iou_below_050_with_overlap")
    if iou < .10:
        return "insufficient_overlap", tags
    if "excessive_area" in tags:
        return "excessive_area", tags
    if "fragmented" in tags:
        return "fragmented", tags
    return "overlap_other", tags


def measure(gt, pred, valid=None, *, warning=False):
    gt, pred = mask_inputs(gt, pred, valid)
    result = scores(gt, pred)
    g, p, tp = (result[k] for k in ("gt_pixels", "predicted_pixels", "intersection_pixels"))
    valid_n = gt.size if valid is None else int(valid.sum())
    if not valid_n:
        result["dice"] = result["iou"] = None
    gt_cc, p_cc = components(gt, pred)
    displacement = None
    if gt_cc["centroid_xy"] is not None and p_cc["centroid_xy"] is not None:
        displacement = hypot(*(x - y for x, y in zip(gt_cc["centroid_xy"], p_cc["centroid_xy"], strict=True)))
    primary, tags = classify(g, p, tp, result["iou"], p_cc["substantial_components"], warning)
    return {**result, "primary": primary if valid_n else "unassessable_no_valid_pixels", "tags": tags,
            "valid_pixels": valid_n, "native_pixels": gt.size, "void_pixels": gt.size - valid_n,
            "background_pixels": valid_n - g, "tp": tp, "fp": p - tp, "fn": g - tp,
            "gt_coverage": tp / g if g else None, "pred_gt_area_ratio": p / g if g else None,
            "gt_components": gt_cc, "pred_components": p_cc,
            "centroid_displacement_px": displacement,
            "centroid_displacement_diagonal_fraction": None if displacement is None else displacement / hypot(*gt.shape)}


def change_pixels(gt, before, after):
    gt, before = mask_inputs(gt, before)
    _, after = mask_inputs(gt, after)
    removed = before & ~after
    added = after & ~before
    return {"shared_foreground": int(np.count_nonzero(before & after)),
            "removed_tp": int(np.count_nonzero(removed & gt)), "added_tp": int(np.count_nonzero(added & gt)),
            "removed_fp": int(np.count_nonzero(removed & ~gt)), "added_fp": int(np.count_nonzero(added & ~gt))}


def removed_components(before, after):
    if not before.any():
        return {"removed_whole_components": 0, "removed_whole_component_pixels": 0,
                "surviving_components": 0, "removed_from_surviving_components": 0}
    labels, count = ndimage.label(before, structure=EIGHT)
    areas = np.bincount(labels[before], minlength=count + 1)[1:]
    shared = np.bincount(labels[before & after], minlength=count + 1)[1:]
    absent = shared == 0
    return {"removed_whole_components": int(absent.sum()),
            "removed_whole_component_pixels": int(areas[absent].sum()),
            "surviving_components": int((~absent).sum()),
            "removed_from_surviving_components": int((areas[~absent] - shared[~absent]).sum())}


def distribution(values, bins=None):
    valid = [float(v) for v in values if v is not None]
    result = {"n": len(valid), "undefined": len(values) - len(valid), "min": min(valid, default=None),
              "median": median(valid) if valid else None,
              "p95": float(np.quantile(valid, .95)) if valid else None, "max": max(valid, default=None)}
    if bins is not None:
        counts = Counter(int(np.searchsorted(bins, v, side="right")) for v in valid)
        result["histogram"] = {"edges": list(bins), "interval_counts": [counts[i] for i in range(len(bins) + 1)],
                               "rule": "left-inclusive; final bin includes the last edge"}
    return result


def transitions(pairs, cutoff):
    def hit(row):
        return row["intersection_pixels"] > 0 if cutoff is None else row["iou"] >= cutoff

    counts = Counter((hit(a), hit(b)) for a, b in pairs)
    gains, losses = counts[False, True], counts[True, False]
    return {"denominator": len(pairs), "gains": gains, "losses": losses, "net": gains - losses,
            "both": counts[True, True], "neither": counts[False, False]}


def sum_fields(rows, keys):
    return {key: sum(r[key] for r in rows) for key in keys}
