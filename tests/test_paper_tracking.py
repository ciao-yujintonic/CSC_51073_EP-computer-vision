import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codes"))

import layout as L
from detect_markers import create_detector, detect
from paper_markers import HOLD_FRAMES, SheetTracker


class PaperTrackingTests(unittest.TestCase):
    def test_printed_markers_and_perspective_coordinates(self):
        image = cv2.imread(str(ROOT / "print" / "markers_a4.png"))
        found = detect(image, create_detector())
        self.assertEqual(set(found), set(L.SHEET_IDS))
        height, width = image.shape[:2]
        transform = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [width, 0], [width, height], [0, height]]),
            np.float32([[100, 120], [1700, 50], [1600, 1150], [180, 1000]]),
        )
        warped = cv2.warpPerspective(image, transform, (1800, 1200), borderValue=(255, 255, 255))
        found = detect(warped, create_detector())
        self.assertEqual(set(found), set(L.SHEET_IDS))
        tracker = SheetTracker()
        self.assertTrue(tracker.update(found))
        for center in (L.DONUT_C, L.RECT_C):
            original_px = np.float32([[[center[0] * width / L.SHEET_W,
                                        center[1] * height / L.SHEET_H]]])
            projected = cv2.perspectiveTransform(original_px, transform)[0, 0]
            np.testing.assert_allclose(tracker.to_paper(projected), center, atol=0.5)

    def test_partial_visibility_hold_expiry_and_recovery(self):
        found = {i: np.float32(L.marker_corners(i)) * 4 + 50 for i in L.SHEET_IDS}
        tracker = SheetTracker()
        # Three spread-out markers can track both playing areas.
        self.assertTrue(tracker.update({i: found[i] for i in (0, 4, 8)}))
        for _ in range(HOLD_FRAMES):
            self.assertTrue(tracker.update({}))
        self.assertFalse(tracker.update({}))
        self.assertTrue(tracker.update(found))
        self.assertEqual(tracker.lost, 0)
        # Markers along only the top edge must not initialize tracking.
        self.assertFalse(SheetTracker().update({i: found[i] for i in (0, 1, 2, 3, 4)}))


if __name__ == "__main__":
    unittest.main()
