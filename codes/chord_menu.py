"""Chord selection and pinch controls for the paper player."""

from dataclasses import dataclass
import math

ROOTS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Display name, chord suffix, semitone intervals from the root.
QUALITIES = (
    ("major", "", (0, 4, 7)),
    ("minor", "m", (0, 3, 7)),
    ("7", "7", (0, 4, 7, 10)),
    ("maj7", "maj7", (0, 4, 7, 11)),
    ("m7", "m7", (0, 3, 7, 10)),
    ("sus2", "sus2", (0, 2, 7)),
    ("sus4", "sus4", (0, 5, 7)),
    ("dim", "dim", (0, 3, 6)),
    ("aug", "aug", (0, 4, 8)),
)
MAX_CHORDS = 12

# Thumb/index gap relative to palm width; the gap between these thresholds
# keeps small landmark fluctuations from releasing a held pinch.
PINCH_CLOSE = 0.32
PINCH_RELEASE = 0.42


@dataclass(frozen=True)
class Chord:
    root: str
    quality: int = 0

    @property
    def name(self):
        return self.root + QUALITIES[self.quality][1]

    @property
    def frequencies(self):
        midi_root = 60 + ROOTS.index(self.root)
        return tuple(
            440 * 2 ** ((midi_root + offset - 69) / 12)
            for offset in QUALITIES[self.quality][2]
        )


@dataclass(frozen=True)
class Button:
    action: str
    value: object
    label: str
    rect: tuple
    selected: bool = False

    def contains(self, point):
        x, y = point
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1


class ChordMenu:
    def __init__(self):
        self.chords = [Chord(root) for root in ("C", "D", "E")]
        self.root = "C"
        self.quality = 0
        self.message = "Point + pinch to select"

    @property
    def candidate(self):
        return Chord(self.root, self.quality)

    def buttons(self):
        buttons = []
        for i, root in enumerate(ROOTS):
            x = 32 + i * 19.5
            buttons.append(
                Button("root", root, root, (x, 40, x + 18, 52), root == self.root)
            )
        for i, (label, _, _) in enumerate(QUALITIES):
            x = 32 + i * 26
            buttons.append(
                Button("quality", i, label, (x, 55, x + 24, 67), i == self.quality)
            )
        buttons.extend(
            [
                Button("add", None, "ADD " + self.candidate.name, (32, 71, 102, 83)),
            ]
        )
        return buttons

    def hit(self, point):
        return next((b for b in self.buttons() if b.contains(point)), None)

    def activate(self, button):
        if button.action == "root":
            self.root = button.value
        elif button.action == "quality":
            self.quality = button.value
        elif button.action == "add":
            chord = self.candidate
            if chord in self.chords:
                self.message = chord.name + " already added"
            elif len(self.chords) >= MAX_CHORDS:
                self.message = "Circle full (12 chords)"
            else:
                self.chords.append(chord)
                self.message = "Added " + chord.name
                return chord
        return None

    def remove_at(self, index):
        if 0 <= index < len(self.chords):
            removed = self.chords.pop(index)
            self.message = f"Removed {removed.name}"
            return removed
        return None


class PinchSelector:
    """One click per pinch; require an observed release after tracking loss.

    Samples are (paper fingertip position, thumb/index distance / palm width).
    A global latch prevents repeated clicks while either hand remains pinched.
    """

    def __init__(self):
        self.armed = False

    def update(self, samples):
        if not samples:
            self.armed = False
            return None
        if all(ratio >= PINCH_RELEASE for _, ratio in samples):
            self.armed = True
        closed = next((point for point, ratio in samples if ratio <= PINCH_CLOSE), None)
        if closed is not None and self.armed:
            self.armed = False
            return closed
        return None


class LongPinchDeleter:
    def __init__(self, hold_seconds=1.2):
        self.hold_seconds = hold_seconds
        self.armed = False
        self.target = None
        self.started_at = None
        self.progress = 0.0

    def reset(self):
        self.target = None
        self.started_at = None
        self.progress = 0.0

    def update(self, sector, ratio, now):
        # Hand not detected in the donut
        if ratio is None or sector < 0:
            self.armed = False
            self.reset()
            return None

        # Fingers released: ready for a new pinch
        if ratio >= PINCH_RELEASE:
            self.armed = True
            self.reset()
            return None

        # A hold starts below CLOSE, but continues until RELEASE. This
        # hysteresis tolerates landmark jitter throughout the long pinch.
        if not self.armed:
            return None

        if self.target is None:
            if ratio > PINCH_CLOSE:
                return None
            self.target = sector
            self.started_at = now

        # Moved to a different sector: cancel
        elif self.target != sector:
            self.armed = False
            self.reset()
            return None

        # Calculate hold progress
        elapsed = now - self.started_at
        self.progress = min(elapsed / self.hold_seconds, 1.0)

        # Delete after 1.2 seconds
        if self.progress >= 1.0:
            deleted_sector = self.target

            self.armed = False
            self.reset()

            return deleted_sector

        return None


def pinch_ratio(hand, width, height):
    def distance(a, b):
        return math.hypot(
            (hand[a].x - hand[b].x) * width, (hand[a].y - hand[b].y) * height
        )

    return distance(4, 8) / max(distance(5, 17), 1.0)
