import argparse
import time
import cv2
import numpy as np
import sounddevice as sd
from pathlib import Path
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

import layout as L
from chord_menu import (
    ChordMenu,
    PinchSelector,
    LongPinchDeleter,
    PINCH_CLOSE,
    pinch_ratio,
)
from detect_markers import create_detector, detect, open_camera
from paper_markers import SheetTracker
from pie_player import SAMPLE_RATE, make_chord, sector_at, StrumDetector
from track_hands import create_landmarker, detect_hands, draw_hand, to_pixel

INK, GREEN = (40, 40, 40), (
    0,
    200,
    0,
)  # dark overlay lines: they must be visible on white paper


# ---------- drawing: shapes are defined in paper mm, projected to the image with the zone's homography ----------
def arc(
    center, r, deg0, deg1, n=24
):  # points on a circle, angle = degrees clockwise from 12 o'clock / (n, 2) mm
    th = np.radians(np.linspace(deg0, deg1, n))
    return np.stack([center[0] + r * np.sin(th), center[1] - r * np.cos(th)], axis=1)


def poly(zone, pts_mm):  # paper mm -> int32 pixel polygon for cv2
    return zone.to_image(pts_mm).astype(np.int32)


def blend_fill(frame, polygon, color, alpha=0.4):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_donut(frame, zone, active, chords):  # active: highlighted sector (-1 = none)
    c, R = L.DONUT_C, L.OUTER_R
    r = R * L.INNER_RATIO
    n = len(chords)
    step = 360 / max(n, 1)
    if active >= 0:
        piece = np.vstack(
            [
                arc(c, R, active * step, (active + 1) * step),
                arc(c, r, (active + 1) * step, active * step),
            ]
        )
        blend_fill(frame, poly(zone, piece), GREEN)
    for rad in (R, r):
        cv2.polylines(frame, [poly(zone, arc(c, rad, 0, 360, 72))], True, INK, 2)
    for i in range(n):
        if n > 1:
            p0, p1 = poly(
                zone,
                np.vstack(
                    [arc(c, r, i * step, i * step, 1), arc(c, R, i * step, i * step, 1)]
                ),
            )
            cv2.line(frame, tuple(p0), tuple(p1), INK, 2)
        mid = poly(zone, arc(c, (R + r) / 2, (i + 0.5) * step, (i + 0.5) * step, 1))[0]
        label = chords[i].name
        scale = min(0.8, 3.5 / max(len(label), 1))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(
            frame,
            label,
            (mid[0] - tw // 2, mid[1] + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            INK,
            2,
        )


def draw_chord_menu(frame, sheet, menu, samples):
    # Render in paper coordinates so the controls follow the same homography.
    def corners(rect):
        x0, y0, x1, y1 = rect
        return np.float32([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    def label(text, rect, color=INK):
        x0, y0, x1, y1 = rect
        projected = sheet.to_image(corners(rect))
        center = sheet.to_image([((x0 + x1) / 2, (y0 + y1) / 2)])[0]
        width = min(
            np.linalg.norm(projected[1] - projected[0]),
            np.linalg.norm(projected[2] - projected[3]),
        )
        height = min(
            np.linalg.norm(projected[3] - projected[0]),
            np.linalg.norm(projected[2] - projected[1]),
        )
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)
        scale = max(0.1, min(0.8, (width - 8) / max(tw, 1), height * 0.5 / max(th, 1)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.putText(
            frame,
            text,
            (int(center[0] - tw / 2), int(center[1] + th / 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )

    label("ROOT / TYPE - release between pinches", (32, 28, 264, 39))
    label(menu.message, (106, 71, 264, 83))
    for button in menu.buttons():
        hovering = any(button.contains(point) for point, _ in samples)
        polygon = poly(sheet, corners(button.rect))
        if button.selected:
            blend_fill(frame, polygon, GREEN)
        cv2.polylines(
            frame, [polygon], True, INK, 2 if button.selected or hovering else 1
        )
        label(button.label, button.rect)
    for point, ratio in samples:
        if menu.hit(point) is not None:
            pixel = tuple(sheet.to_image([point])[0].astype(int))
            cv2.circle(
                frame, pixel, 6, (0, 140, 255) if ratio <= PINCH_CLOSE else GREEN, 2
            )


def rect_corners():  # strum zone corners in paper mm: TL, TR, BR, BL
    x0, y0 = L.RECT_C[0] - L.RECT_W / 2, L.RECT_C[1] - L.RECT_H / 2
    x1, y1 = L.RECT_C[0] + L.RECT_W / 2, L.RECT_C[1] + L.RECT_H / 2
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], np.float32)


def draw_strum(
    frame, zone, active, volume
):  # active: a hand is inside / volume: last strum volume (0..1)
    corners = rect_corners()
    if active:
        blend_fill(frame, poly(zone, corners), GREEN, 0.2)
    cv2.polylines(frame, [poly(zone, corners)], True, INK, 2)
    divider = poly(
        zone,
        [
            (L.RECT_C[0], L.RECT_C[1] - L.RECT_H / 2),
            (L.RECT_C[0], L.RECT_C[1] + L.RECT_H / 2),
        ],
    )
    cv2.line(frame, tuple(divider[0]), tuple(divider[1]), INK, 2)
    for offset, label in [(-L.RECT_W / 2 + 3, "STRUM -1 OCT"), (3, "STRUM ORIGINAL")]:
        position = poly(zone, [(L.RECT_C[0] + offset, L.RECT_C[1] - L.RECT_H / 2 + 8)])[
            0
        ]
        cv2.putText(
            frame, label, tuple(position), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1
        )
    (x0, y0), (x1, y1) = corners[0], corners[2]
    top = (
        y1 - 2 - volume * (L.RECT_H - 4)
    )  # volume bar along the right edge, inside the rectangle
    bar = np.array(
        [(x1 - 6, y1 - 2), (x1 - 2, y1 - 2), (x1 - 2, top), (x1 - 6, top)], np.float32
    )
    cv2.fillPoly(frame, [poly(zone, bar)], GREEN)


# ---------- hit tests in paper mm ----------
def donut_sector(
    hands, W, H, zone, count
):  # sector under any index fingertip, -1 if none
    if count == 0:
        return -1
    inner = L.OUTER_R * L.INNER_RATIO
    for hand in hands:
        p = zone.to_paper(to_pixel(hand[HandLandmark.INDEX_FINGER_TIP], W, H))
        s = sector_at(p, L.DONUT_C, inner, L.OUTER_R, count)
        if s >= 0:
            return s
    return -1


def strum_position(hands, W, H, zone):
    """Return vertical position and octave for the strumming fingertip."""
    for hand in hands:
        point = zone.to_paper(to_pixel(hand[HandLandmark.INDEX_FINGER_TIP], W, H))
        hit = strum_at(point)
        if hit is not None:
            return hit
    return None, None


def strum_at(point):
    x, y = point
    t = (y - (L.RECT_C[1] - L.RECT_H / 2)) / L.RECT_H
    if abs(x - L.RECT_C[0]) <= L.RECT_W / 2 and 0 <= t <= 1:
        return float(t), -1 if x < L.RECT_C[0] else 0
    return None


def octave_waves(chord):
    return {
        octave: make_chord(tuple(f * 2**octave for f in chord.frequencies))
        for octave in (-1, 0)
    }


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    landmarker = create_landmarker(
        Path(__file__).parent.parent / "models" / "hand_landmarker.task"
    )
    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        raise SystemExit(
            f"camera {args.camera} not opened (try: python detect_markers.py --probe)"
        )
    cam_index = args.camera

    detector = create_detector()
    sheet = SheetTracker()
    menu = ChordMenu()
    pinch = PinchSelector()
    deleter = LongPinchDeleter(hold_seconds=1.2)
    chord_waves = {chord: octave_waves(chord) for chord in menu.chords}
    strum = StrumDetector()
    stroke_octave = -1
    last_volume = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            H, W = frame.shape[
                :2
            ]  # NOT mirrored: ArUco markers are not detected in a flipped image

            found = detect(frame, detector)
            sheet.update(found)
            result = detect_hands(landmarker, frame)
            hands = result.hand_landmarks

            samples = []
            if sheet.valid and sheet.lost == 0:
                samples = [
                    (
                        sheet.to_paper(
                            to_pixel(hand[HandLandmark.INDEX_FINGER_TIP], W, H)
                        ),
                        pinch_ratio(hand, W, H),
                    )
                    for hand in hands
                ]
            # Only menu hands participate in menu release/click detection.
            # A pinched playing hand must not block the selecting hand.
            click = pinch.update(
                [
                    (point, ratio)
                    for point, ratio in samples
                    if menu.hit(point) is not None
                ]
            )
            editing = False
            if click is not None:
                button = menu.hit(click)
                if button is not None:
                    editing = True
                    added = menu.activate(button)
                    if added is not None:
                        chord_waves[added] = octave_waves(added)

            # Pair each sector with the ratio from that same hand. Ambiguous
            # two-hand input in the donut cancels instead of switching owners.
            donut_samples = []
            if not editing and menu.chords:
                for point, ratio in samples:
                    sector = sector_at(
                        point,
                        L.DONUT_C,
                        L.OUTER_R * L.INNER_RATIO,
                        L.OUTER_R,
                        len(menu.chords),
                    )
                    if sector >= 0:
                        donut_samples.append((sector, ratio))
            sector, ratio = donut_samples[0] if len(donut_samples) == 1 else (-1, None)
            removed_index = deleter.update(sector, ratio, time.monotonic())
            if removed_index is not None:
                removed = menu.remove_at(removed_index)
                if removed is not None:
                    chord_waves.pop(removed, None)
                    sd.stop()
                    editing = True

            hover, sy, octave = -1, None, None
            if sheet.valid and not editing and deleter.target is None:
                hover = donut_sector(hands, W, H, sheet, len(menu.chords))
                sy, octave = strum_position(hands, W, H, sheet)
            # Keep the octave chosen at stroke onset, including a fast exit.
            if strum.attack_start is None and octave is not None:
                stroke_octave = octave
            volume = strum.update(sy, time.monotonic())
            if (
                volume is not None and hover >= 0
            ):  # a stroke while a chord is held -> play it at that volume
                sd.play(
                    chord_waves[menu.chords[hover]][stroke_octave] * volume, SAMPLE_RATE
                )
                last_volume = volume

            if sheet.valid:
                draw_donut(frame, sheet, hover, menu.chords)
                draw_strum(frame, sheet, sy is not None, last_volume)

                # Draw deletion progress along the selected sector
                if deleter.target is not None:
                    step = 360 / len(menu.chords)

                    start_angle = deleter.target * step
                    end_angle = start_angle + step * deleter.progress

                    progress_arc = arc(
                        L.DONUT_C,
                        L.OUTER_R + 3,
                        start_angle,
                        end_angle,
                        30,
                    )

                    cv2.polylines(
                        frame,
                        [poly(sheet, progress_arc)],
                        False,
                        (0, 0, 255),  # Red
                        4,
                    )
            for hand in hands:
                draw_hand(frame, hand, "")

            if sheet.valid:
                draw_chord_menu(frame, sheet, menu, samples)
            cv2.putText(
                frame,
                f"Last strum: {last_volume:.0%} gain | {strum.last_speed:.1f} zone/s",
                (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
            )

            state = (
                "tracking" if sheet.lost == 0 else ("held" if sheet.valid else "LOST")
            )
            color = (
                GREEN
                if sheet.lost == 0
                else ((0, 200, 255) if sheet.valid else (0, 0, 255))
            )
            cv2.putText(
                frame,
                f"sheet: {state} ({sheet.n_used} markers)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )
            cv2.putText(
                frame,
                f"camera {cam_index}  (keys: 1 -> cam 0, 2 -> cam 1, q: quit)",
                (10, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            cv2.imshow("paper player", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key <= ord("9"):  # number key k -> camera index k - 1
                new_index = key - ord("1")
                if new_index != cam_index:
                    new_cap = open_camera(new_index, args.width, args.height)
                    if new_cap is None:
                        print(
                            f"camera {new_index} not available, staying on camera {cam_index}"
                        )
                    else:
                        cap.release()
                        cap, cam_index = new_cap, new_index
                        sheet = SheetTracker()
                        pinch = PinchSelector()
                        deleter = LongPinchDeleter(hold_seconds=1.2)
                        strum = StrumDetector()
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
