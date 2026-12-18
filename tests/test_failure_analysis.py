import unittest
import numpy as np

from kozai.research.failure_analysis import (
    change_pixels, classify, distribution, measure, removed_components, transitions,
)
from kozai.research.metrics import AuditBlock

class SpatialDiagnosticsTests(unittest.TestCase):
    def test_blank_and_off_target_and_undefined_geometry(self):
        gt = np.zeros((10, 12), bool)
        gt[1:3, 1:3] = True
        pred = np.zeros_like(gt)
        result = measure(gt, pred)
        self.assertEqual(result["primary"], "blank_prediction")
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 0, 4))
        self.assertIsNone(result["centroid_displacement_px"])
        self.assertIsNone(result["pred_components"]["nearest_gap_px"])
        pred[2, 5] = True
        result = measure(gt, pred)
        self.assertEqual(result["primary"], "off_target")
        self.assertEqual(result["pred_components"]["nearest_gap_px"], 3)
        self.assertEqual(result["pred_components"]["nearest_gap_diagonal_fraction"], 3 / np.hypot(*gt.shape))
        self.assertEqual(result["pred_components"]["parts"][0]["nearest_opposite_component"], 1)

    def test_eight_connectivity_hole_border_and_component_centroid(self):
        gt = np.zeros((12, 15), bool)
        pred = np.zeros_like(gt)
        gt[0:5, 1:6] = True
        pred |= gt
        pred[1:4, 2:5] = False
        pred[5, 6] = True  # diagonal contact
        pred[8:11, 10:13] = True
        result = measure(gt, pred)
        components = result["pred_components"]
        self.assertEqual(len(components["parts"]), 2)
        self.assertEqual(components["parts"][0]["holes"], 1)
        self.assertEqual(components["parts"][0]["hole_pixels"], 9)
        self.assertEqual(components["parts"][0]["bbox_xyxy_exclusive"], [1, 0, 7, 6])
        self.assertEqual(components["dominant_component"], 1)
        self.assertTrue(components["border"])
        self.assertEqual(components["parts"][0]["overlap_pixels"], 16)
        self.assertIn("fragmented", result["tags"])

    def test_void_is_explicit_and_empty_empty_has_no_dice_success(self):
        gt = np.zeros((7, 9), bool)
        pred = gt.copy()
        pred[3, 2] = True
        valid = np.ones_like(gt)
        valid[3, 2] = False
        result = measure(gt, pred, valid)
        self.assertEqual(result["primary"], "negative_blank")
        self.assertIsNone(result["dice"])
        self.assertIsNone(result["iou"])
        self.assertEqual((result["valid_pixels"], result["native_pixels"], result["background_pixels"]), (62, 63, 62))
        empty = measure(gt, pred, np.zeros_like(gt))
        self.assertEqual(empty["primary"], "unassessable_no_valid_pixels")
        with self.assertRaisesRegex(AuditBlock, "invalid_void_mask"):
            measure(gt, pred, valid.astype(np.uint8))

    def test_tiny_positive_precedence_and_overlapping_tags(self):
        gt = np.zeros((9, 9), bool)
        gt[1, 1] = True
        pred = gt.copy()
        pred[0:4, :4] = True
        pred[6:8, 6:8] = True
        result = measure(gt, pred, warning=True)
        self.assertEqual(result["primary"], "insufficient_overlap")
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["gt_coverage"], 1)
        self.assertTrue({"geometry_or_annotation_review", "excessive_area", "fragmented"} <= set(result["tags"]))
        self.assertEqual(classify(1, 10, 1, .10, 1)[0], "excessive_area")
        self.assertEqual(classify(2, 2, 1, 1 / 3, 1)[0], "overlap_other")

    def test_negative_fp_components_separate_erasures_and_new_area(self):
        gt = np.zeros((8, 10), bool)
        a = gt.copy()
        a[0, :3] = True
        a[5, 5:8] = True
        b = gt.copy()
        b[0, :2] = True
        b[7, 5:7] = True
        self.assertEqual(change_pixels(gt, a, b), {"shared_foreground": 2, "removed_tp": 0, "added_tp": 0,
                                                  "removed_fp": 4, "added_fp": 2})
        self.assertEqual(removed_components(a, b), {"removed_whole_components": 1,
            "removed_whole_component_pixels": 3, "surviving_components": 1, "removed_from_surviving_components": 1})

    def test_paired_gains_losses_and_histogram_zero_denom(self):
        def row(iou, inter):
            return {"iou": iou, "intersection_pixels": inter}
        pairs = [(row(0, 0), row(.10, 1)), (row(.50, 2), row(0, 0)), (row(.10, 1), row(.50, 2))]
        self.assertEqual(transitions(pairs, .10), {"denominator": 3, "gains": 1, "losses": 1, "net": 0,
                                                  "both": 1, "neither": 0})
        self.assertEqual(transitions(pairs, .50)["losses"], 1)
        self.assertEqual(transitions([], None)["denominator"], 0)
        d = distribution([None, 0, .1, 1], (0, .1, 1))
        self.assertEqual(d["histogram"]["interval_counts"], [0, 1, 1, 1])
        self.assertIsNone(distribution([None])["median"])
