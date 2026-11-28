import cv2

# Physical layout of the printed sheet. All lengths in millimetres.
# Sheet coordinates: origin = top-left corner of the sheet, x to the right, y downward (same axes as an image).
# The marker generator and (later) the homography code both read this file, so they always agree.

ARUCO_DICT = cv2.aruco.DICT_4X4_50
SHEET_W, SHEET_H = 297, 210  # A4 landscape
MARKER = 12  # marker side (outer edge of the black border)
EDGE_MARGIN = 8  # white paper between the sheet edge and marker border
SHEET_C = (SHEET_W / 2, SHEET_H / 2)

MENU_RECT = (29, 28, 267, 86)  # reserved top panel, separate from playing areas

# Donut zone (blank circle on paper; the safe zone and the pie pieces are drawn on screen)
DONUT_C = (96, 137)  # center
OUTER_R = 48
INNER_RATIO = 0.4  # safe zone radius = INNER_RATIO * OUTER_R

# Strum zone
RECT_C = (212, 137)  # center
RECT_W, RECT_H = 100, 96


def border_marker_centers():
    """Five markers on each horizontal edge, plus one on each side."""
    inset = EDGE_MARGIN + MARKER / 2
    xs = [inset + k * (SHEET_W - 2 * inset) / 4 for k in range(5)]
    return ([(x, inset) for x in xs]
            + [(SHEET_W - inset, SHEET_H / 2)]
            + [(x, SHEET_H - inset) for x in reversed(xs)]
            + [(inset, SHEET_H / 2)])


# IDs 0..11 clockwise around the sheet, starting at the top-left.
MARKERS = dict(enumerate(border_marker_centers()))
SHEET_IDS = tuple(MARKERS)


def marker_corners(marker_id):  # 4 corners (mm) in ArUco order: top-left, top-right, bottom-right, bottom-left
    cx, cy = MARKERS[marker_id]
    h = MARKER / 2
    return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
