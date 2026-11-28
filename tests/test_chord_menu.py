import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'codes'))
from chord_menu import Chord, ChordMenu, PinchSelector, LongPinchDeleter, MAX_CHORDS, ROOTS, pinch_ratio


class ChordMenuTests(unittest.TestCase):
    def click(self, menu, action, value=None):
        button = next(b for b in menu.buttons() if b.action == action and b.value == value)
        x0, y0, x1, y1 = button.rect
        return menu.activate(menu.hit(((x0 + x1) / 2, (y0 + y1) / 2)))

    def test_add_selected_chord_and_duplicate(self):
        menu = ChordMenu()
        self.click(menu, 'root', 'A')
        self.click(menu, 'quality', 1)
        added = self.click(menu, 'add')
        self.assertEqual(added.name, 'Am')
        self.assertEqual(len(menu.chords), 4)
        self.assertAlmostEqual(added.frequencies[0], 440)
        self.assertAlmostEqual(added.frequencies[1] / 440, 2 ** (3 / 12))
        self.assertIsNone(self.click(menu, 'add'))
        self.assertEqual(len(menu.chords), 4)
        self.assertIn('already', menu.message)

    def test_full_circle(self):
        menu = ChordMenu()
        menu.chords = [Chord(root) for root in ROOTS]
        self.click(menu, 'quality', 4)
        self.assertIsNone(self.click(menu, 'add'))
        self.assertEqual(len(menu.chords), MAX_CHORDS)

    def test_pinch_release_hysteresis_and_tracking_loss(self):
        selector = PinchSelector()
        point = (50, 45)
        self.assertIsNone(selector.update([(point, 0.2)]))
        selector.update([(point, 0.8)])
        self.assertEqual(selector.update([(point, 0.2)]), point)
        self.assertIsNone(selector.update([(point, 0.2)]))
        self.assertIsNone(selector.update([(point, 0.4)]))
        self.assertIsNone(selector.update([(point, 0.2)]))
        selector.update([(point, 0.8)])
        selector.update([])
        self.assertIsNone(selector.update([(point, 0.2)]))
        selector.update([(point, 0.8)])
        self.assertEqual(selector.update([(point, 0.2)]), point)

    def test_small_release_can_select_again(self):
        selector = PinchSelector()
        point = (50, 45)
        for _ in range(2):
            self.assertIsNone(selector.update([(point, 0.43)]))
            self.assertEqual(selector.update([(point, 0.31)]), point)
            self.assertIsNone(selector.update([(point, 0.31)]))

    def test_long_pinch_tolerates_gap_jitter_and_deletes_only_once(self):
        deleter = LongPinchDeleter()
        deleter.update(1, 0.43, 0.0)
        self.assertIsNone(deleter.update(1, 0.31, 0.1))
        self.assertIsNone(deleter.update(1, 0.38, 0.7))
        self.assertAlmostEqual(deleter.progress, 0.5)
        self.assertEqual(deleter.update(1, 0.35, 1.4), 1)
        self.assertIsNone(deleter.update(1, 0.2, 3.0))
        self.assertIsNone(deleter.target)
        deleter.update(1, 0.43, 3.1)
        deleter.update(1, 0.2, 3.2)
        self.assertEqual(deleter.update(1, 0.2, 4.5), 1)

    def test_long_pinch_cancels_on_release_exit_or_tracking_loss(self):
        for sector, ratio in [(1, 0.43), (-1, 0.2), (-1, None), (2, 0.2)]:
            with self.subTest(sector=sector, ratio=ratio):
                deleter = LongPinchDeleter()
                deleter.update(1, 0.6, 0.0)
                deleter.update(1, 0.2, 0.1)
                self.assertIsNone(deleter.update(sector, ratio, 0.7))
                self.assertIsNone(deleter.target)
                self.assertEqual(deleter.progress, 0.0)
                self.assertIsNone(deleter.update(1, 0.2, 2.0))

    def test_long_pinch_requires_observed_release(self):
        deleter = LongPinchDeleter()
        self.assertIsNone(deleter.update(0, 0.2, 0.0))
        self.assertIsNone(deleter.update(0, 0.2, 2.0))

    def test_pinch_ratio_is_resolution_independent(self):
        hand = [SimpleNamespace(x=0.0, y=0.0) for _ in range(21)]
        hand[17].x = 0.2
        hand[8].x = 0.04
        self.assertAlmostEqual(pinch_ratio(hand, 1920, 1080), 0.2)
        self.assertAlmostEqual(pinch_ratio(hand, 960, 540), 0.2)


if __name__ == '__main__':
    unittest.main()
