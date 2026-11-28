import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'codes'))
from pie_player import StrumDetector, make_chord


class StrumTests(unittest.TestCase):
    def stroke(self, speeds):
        detector = StrumDetector()
        y, t = 0.0, 0.0
        detector.update(y, t)
        outputs = []
        for speed in speeds:
            t += 0.02
            y += speed * 0.02
            volume = detector.update(y, t)
            if volume is not None:
                outputs.append(volume)
        return detector, outputs

    def test_acceleration_changes_played_wave_amplitude(self):
        # Identical initial movement, different acceleration after crossing the threshold.
        _, soft = self.stroke([0.6] * 10)
        _, medium = self.stroke([0.6] + [2.5] * 9)
        detector, hard = self.stroke([0.6] + [5.0] * 9)
        self.assertEqual(len(soft), 1)
        self.assertEqual(len(medium), 1)
        self.assertEqual(len(hard), 1)
        self.assertLess(soft[0], medium[0])
        self.assertLess(medium[0], hard[0])
        self.assertAlmostEqual(detector.last_speed, 5.0)
        wave = make_chord((261.63, 329.63, 392))
        rms = lambda data: np.sqrt(np.mean(data ** 2))
        self.assertGreater(rms(wave * hard[0]) / rms(wave * soft[0]), 8)

    def test_no_trigger_for_slow_motion(self):
        _, outputs = self.stroke([0.2] * 20)
        self.assertEqual(outputs, [])

    def test_exit_finishes_once_and_reentry_does_not_jump(self):
        detector = StrumDetector()
        detector.update(0.1, 0)
        self.assertIsNone(detector.update(0.2, 0.02))
        self.assertIsNotNone(detector.update(None, 0.04))
        self.assertIsNone(detector.update(None, 0.06))
        self.assertIsNone(detector.update(0.9, 0.08))

    def test_pause_rearms_and_long_gap_discards_pending_attack(self):
        detector, outputs = self.stroke([2.0] * 10)
        self.assertEqual(len(outputs), 1)
        self.assertIsNone(detector.update(detector.prev_y, 0.22))
        self.assertTrue(detector.armed)
        detector.update(detector.prev_y + 0.04, 0.24)
        self.assertIsNotNone(detector.attack_start)
        self.assertIsNone(detector.update(0.8, 1.0))
        self.assertIsNone(detector.attack_start)


if __name__ == '__main__':
    unittest.main()
