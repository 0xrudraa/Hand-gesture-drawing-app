#!/usr/bin/env python3
"""
Air CAD & Smart Sketch Studio
=============================
Gesture-driven CAD sketching with a webcam.

Requirements : Python 3.14+, mediapipe 1.2.3+, opencv-python, numpy, fpdf2 (or fpdf)
Model file   : hand_landmarker.task  (place next to main.py)
               https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Modes        : 1 POLYGON | 2 AUTO-SHAPE | 3 WRITE | 4 MEASURE  (M cycles, W jumps to WRITE)
Keys         : [M] Mode  [1-4] Jump  [K] Calibrate  [Z] Undo  [E] Erase ink  [S] PDF  [C] Clear  [Q] Quit
"""

import math
import operator
import os
import sys
import tempfile
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from fpdf import FPDF

# --------------------------------------------------------------------------- #
# MediaPipe Tasks API aliases (modern API only)
# --------------------------------------------------------------------------- #
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"

# Safe landmark extraction
get0 = operator.itemgetter(0)    # wrist
get4 = operator.itemgetter(4)    # thumb tip
get6 = operator.itemgetter(6)    # index PIP
get8 = operator.itemgetter(8)    # index tip
get10 = operator.itemgetter(10)  # middle PIP
get12 = operator.itemgetter(12)  # middle tip

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
W, H = 1280, 720
PIXELS_PER_CM = 38.0
CARD_WIDTH_CM = 8.56            # ISO/IEC 7810 ID-1
PINCH_THRESHOLD = 38
PINCH_RELEASE_MARGIN = 12
SNAP_RADIUS = 35
DUPLICATE_RADIUS = 15
HUD_HEIGHT = 52
GRID_STEP_LIVE = 60
GRID_STEP_PDF = 40
WINDOW_NAME = "Air CAD & Smart Sketch Studio"

MODES = ["POLYGON", "AUTO-SHAPE", "WRITE", "MEASURE"]
MODE_HINTS = {
    "POLYGON": "Pinch to drop vertex | Hover near start to close shape",
    "AUTO-SHAPE": "Point with index finger to draw | Raise 2 fingers to snap shape",
    "WRITE": "Index up + middle folded = pen DOWN (write) | 2 fingers up = pen UP",
    "MEASURE": "Hold an object in view for live size | Pinch inside its box to pin it",
}

MEASURE_MIN_AREA = 3000        # px^2 at full resolution
MEASURE_MAX_FRAC = 0.6         # ignore blobs covering > 60% of the frame
MEASURE_MAX_OBJECTS = 4

# BGR palette
COL_CYAN = (255, 210, 60)
COL_MINT = (130, 255, 100)
COL_AMBER = (80, 180, 255)
COL_MAGENTA = (210, 130, 255)
COL_CHARCOAL = (35, 32, 28)
COL_WHITE = (245, 245, 245)
COL_GRID_LIVE = (55, 50, 45)
COL_TINT = (28, 24, 20)
COL_GUIDE = (150, 140, 130)

THEME_LIVE = {
    "line": COL_CYAN,
    "vertex": COL_MINT,
    "circle": COL_MAGENTA,
    "edge_border": COL_CYAN,
    "angle_border": COL_MINT,
    "summary_border": COL_CYAN,
    "circle_border": COL_MAGENTA,
    "badge_fill": COL_CHARCOAL,
    "badge_text": COL_WHITE,
}

THEME_PDF = {
    "line": (20, 20, 20),
    "vertex": (0, 120, 215),
    "circle": (20, 20, 20),
    "edge_border": (20, 20, 20),
    "angle_border": (0, 120, 215),
    "summary_border": (0, 120, 215),
    "circle_border": (0, 120, 215),
    "badge_fill": (245, 247, 250),
    "badge_text": (20, 20, 20),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------- #
# Math utilities
# --------------------------------------------------------------------------- #
def calc_distance_cm(p1, p2, active_scale=PIXELS_PER_CM):
    """Euclidean distance between two pixel points, in centimetres."""
    (x1, y1), (x2, y2) = p1, p2
    return math.hypot(x2 - x1, y2 - y1) / active_scale


def calc_interior_angle(p_prev, p_curr, p_next):
    """Interior angle (degrees) at p_curr formed by p_prev and p_next."""
    v1 = (p_prev[0] - p_curr[0], p_prev[1] - p_curr[1])
    v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
    m1 = math.hypot(*v1)
    m2 = math.hypot(*v2)
    if m1 < 1e-9 or m2 < 1e-9:
        return 0.0
    cos_t = (v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2)
    cos_t = max(-1.0, min(1.0, cos_t))
    return math.degrees(math.acos(cos_t))


def calc_polygon_metrics(pts, active_scale=PIXELS_PER_CM):
    """Return (area_cm2, perimeter_cm) using the Shoelace formula."""
    n = len(pts)
    if n < 3:
        return 0.0, 0.0
    shoelace = 0.0
    edge_px = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        shoelace += x1 * y2 - x2 * y1
        edge_px += math.hypot(x2 - x1, y2 - y1)
    area_px = abs(shoelace) / 2.0
    return area_px / (active_scale ** 2), edge_px / active_scale


def polygon_centroid(pts):
    """Vertex-average centroid (robust for small hand-placed polygons)."""
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def recognize_rough_stroke(stroke):
    """
    Classify a freehand stroke.
    Returns ("CIRCLE", (cx, cy, r)) | ("POLY", [(x, y), ...]) | None.
    """
    if len(stroke) < 15:
        return None
    pts_np = np.array(stroke, dtype=np.int32).reshape(-1, 1, 2)
    perim = cv2.arcLength(pts_np, True)
    area = cv2.contourArea(pts_np)
    if perim < 120 or area < 900:
        return None

    circularity = (4.0 * math.pi * area) / (perim * perim)
    approx = cv2.approxPolyDP(pts_np, 0.038 * perim, True)
    n_vertices = len(approx)

    if circularity > 0.76 and n_vertices >= 6:
        (cx, cy), r = cv2.minEnclosingCircle(pts_np)
        return "CIRCLE", (int(round(cx)), int(round(cy)), int(round(r)))
    if 3 <= n_vertices <= 8:
        verts = [(int(p[0][0]), int(p[0][1])) for p in approx]
        return "POLY", verts
    return None


def detect_objects(frame, exclude_mask=None):
    """
    Find objects in the camera frame and return their rotated bounding boxes
    as (4, 2) int arrays, largest first. Pixels in exclude_mask (the hand) are ignored.
    """
    hw, hh = W // 2, H // 2
    small = cv2.resize(frame, (hw, hh))
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    edges[: HUD_HEIGHT // 2 + 2, :] = 0
    if exclude_mask is not None:
        small_mask = cv2.resize(exclude_mask, (hw, hh), interpolation=cv2.INTER_NEAREST)
        edges[small_mask > 0] = 0

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MEASURE_MIN_AREA / 4.0 or area > MEASURE_MAX_FRAC * hw * hh:
            continue
        rect = cv2.minAreaRect(c)
        (rcx, rcy), (rw, rh), rang = rect
        if min(rw, rh) < 15:
            continue
        # Edge dilation inflates the outline by ~2 px per side (half-res); shrink it back
        rect = ((rcx, rcy), (max(rw - 4.0, 1.0), max(rh - 4.0, 1.0)), rang)
        box = (cv2.boxPoints(rect) * 2.0).astype(np.int32)
        found.append((area, box))
    found.sort(key=lambda t: t[0], reverse=True)
    return [b for _, b in found[:MEASURE_MAX_OBJECTS]]


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def draw_badge(img, text, center, border_color, theme, font_scale=0.45):
    """Compact rectangular pill badge with 1px coloured border."""
    (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 1)
    pad = 5
    cx, cy = int(center[0]), int(center[1])
    p1 = (cx - tw // 2 - pad, cy - th // 2 - pad)
    p2 = (cx + tw // 2 + pad, cy + th // 2 + pad)
    cv2.rectangle(img, p1, p2, theme["badge_fill"], -1, cv2.LINE_AA)
    cv2.rectangle(img, p1, p2, border_color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (cx - tw // 2, cy + th // 2), FONT, font_scale,
                theme["badge_text"], 1, cv2.LINE_AA)


def draw_polygon(img, pts, theme, scale):
    n = len(pts)
    if n < 3:
        return
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], True, theme["line"], 2, cv2.LINE_AA)

    cx, cy = polygon_centroid(pts)

    # Vertices
    for p in pts:
        cv2.circle(img, p, 5, theme["vertex"], -1, cv2.LINE_AA)

    # Edge length badges
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        edge_px = math.hypot(b[0] - a[0], b[1] - a[1])
        if edge_px > 28:
            mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
            draw_badge(img, f"{calc_distance_cm(a, b, scale):.1f} cm", mid,
                       theme["edge_border"], theme)

    # Corner angle badges (offset 28 px outward from centroid)
    for i in range(n):
        prev_p, curr, next_p = pts[i - 1], pts[i], pts[(i + 1) % n]
        ang = calc_interior_angle(prev_p, curr, next_p)
        dx, dy = curr[0] - cx, curr[1] - cy
        mag = math.hypot(dx, dy)
        if mag < 1e-9:
            dx, dy, mag = 0.0, -1.0, 1.0
        pos = (curr[0] + dx / mag * 28, curr[1] + dy / mag * 28)
        draw_badge(img, f"{ang:.0f} deg", pos, theme["angle_border"], theme)

    # Summary badge at centroid
    area_cm2, perim_cm = calc_polygon_metrics(pts, scale)
    draw_badge(img, f"A: {area_cm2:.1f} cm2 | P: {perim_cm:.1f} cm",
               (cx, cy), theme["summary_border"], theme)


def draw_circle_shape(img, circle, theme, scale):
    cx, cy, r = circle
    cv2.circle(img, (cx, cy), r, theme["circle"], 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy), (cx + r, cy), theme["circle_border"], 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 4, theme["vertex"], -1, cv2.LINE_AA)
    rad_cm = r / scale
    area_cm2 = math.pi * rad_cm * rad_cm
    draw_badge(img, f"R: {rad_cm:.1f} cm", (cx + r / 2.0, cy - 16),
               theme["circle_border"], theme)
    draw_badge(img, f"Circle A: {area_cm2:.1f} cm2", (cx, cy + 20),
               theme["circle_border"], theme)


def draw_measure_box(img, box, color, theme, scale):
    """Rotated bounding box of a real object with its side lengths in cm."""
    pts = [(int(p[0]), int(p[1])) for p in box]
    cv2.polylines(img, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
    d01 = calc_distance_cm(pts[0], pts[1], scale)
    d12 = calc_distance_cm(pts[1], pts[2], scale)
    draw_badge(img, f"{d01:.1f} cm", ((pts[0][0] + pts[1][0]) / 2.0, (pts[0][1] + pts[1][1]) / 2.0),
               color, theme)
    draw_badge(img, f"{d12:.1f} cm", ((pts[1][0] + pts[2][0]) / 2.0, (pts[1][1] + pts[2][1]) / 2.0),
               color, theme)
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    draw_badge(img, f"{max(d01, d12):.1f} x {min(d01, d12):.1f} cm", (cx, cy), color, theme)


def render_shapes(img, polygons, circles, theme, scale, measures=()):
    for poly in polygons:
        draw_polygon(img, poly, theme, scale)
    for circ in circles:
        draw_circle_shape(img, circ, theme, scale)
    for box in measures:
        draw_measure_box(img, box, theme["summary_border"], theme, scale)


def draw_grid(img, step, color):
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), color, 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), color, 1)


def build_live_canvas(frame):
    tint = np.full_like(frame, COL_TINT)
    canvas = cv2.addWeighted(frame, 0.65, tint, 0.35, 0)
    draw_grid(canvas, GRID_STEP_LIVE, COL_GRID_LIVE)
    return canvas


def draw_hud(canvas, mode_name, active_scale, calib_active, calib_count):
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (W, HUD_HEIGHT), (20, 18, 16), -1)
    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

    if calib_active:
        cv2.putText(canvas, "CALIBRATION", (14, 22), FONT, 0.6, COL_AMBER, 2, cv2.LINE_AA)
        cv2.putText(canvas,
                    f"Pinch LEFT then RIGHT edge of an ID-1 card "
                    f"({CARD_WIDTH_CM} cm)  [{calib_count}/2]",
                    (14, 44), FONT, 0.5, COL_WHITE, 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, f"MODE: {mode_name}", (14, 22), FONT, 0.6, COL_CYAN, 2, cv2.LINE_AA)
        cv2.putText(canvas, MODE_HINTS[mode_name], (14, 44), FONT, 0.5, COL_WHITE, 1, cv2.LINE_AA)

    scale_txt = f"Scale: {active_scale:.1f} px/cm"
    keys_txt = "[M] Mode  [1-4] Jump  [K] Calibrate  [Z] Undo  [E] Erase  [S] PDF  [C] Clear  [Q] Quit"
    (sw, _), _ = cv2.getTextSize(scale_txt, FONT, 0.5, 1)
    (kw, _), _ = cv2.getTextSize(keys_txt, FONT, 0.45, 1)
    cv2.putText(canvas, scale_txt, (W - sw - 14, 22), FONT, 0.5, COL_MINT, 1, cv2.LINE_AA)
    cv2.putText(canvas, keys_txt, (W - kw - 14, 44), FONT, 0.45, COL_WHITE, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# PDF export
# --------------------------------------------------------------------------- #
def export_pdf(polygons, circles, writing_canvas, active_scale, measures=()):
    now = datetime.now()
    sheet = np.full((H, W, 3), 255, dtype=np.uint8)
    draw_grid(sheet, GRID_STEP_PDF, (242, 244, 247))

    render_shapes(sheet, polygons, circles, THEME_PDF, active_scale, measures)

    mask = writing_canvas.any(axis=2)
    sheet[mask] = (20, 35, 65)  # dark navy ink (BGR tuple as specified)

    # Border frame + title block
    margin = 15
    cv2.rectangle(sheet, (margin, margin), (W - margin, H - margin), (20, 20, 20), 2, cv2.LINE_AA)
    block_top = H - margin - 34
    cv2.line(sheet, (margin, block_top), (W - margin, block_top), (20, 20, 20), 2, cv2.LINE_AA)
    footer = (f"AIR-CAD SMART STUDIO | CALIBRATED SCALE: {active_scale:.1f} PX/CM | "
              f"{now.strftime('%Y-%m-%d %H:%M:%S')}")
    cv2.putText(sheet, footer, (margin + 14, block_top + 23), FONT, 0.55,
                (20, 20, 20), 1, cv2.LINE_AA)

    filename = now.strftime("air_cad_%Y%m%d_%H%M%S.pdf")
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        cv2.imwrite(tmp_path, sheet)
        pdf = FPDF(orientation="L", unit="mm", format="A4")
        pdf.add_page()
        pdf.image(tmp_path, x=10, y=10, w=277)
        pdf.output(filename)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
    return filename


# --------------------------------------------------------------------------- #
# Stroke commit helper
# --------------------------------------------------------------------------- #
def commit_auto_stroke(stroke, polygons, circles, history_stack):
    result = recognize_rough_stroke(stroke)
    if result is None:
        return "Stroke not recognized"
    kind, data = result
    if kind == "CIRCLE":
        circles.append(data)
        history_stack.append("CIRCLE")
        return "Snapped to circle"
    polygons.append(data)
    history_stack.append("POLY")
    return f"Snapped to {len(data)}-sided polygon"


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: '{MODEL_PATH}' not found next to main.py.\n"
              "Download it from:\n"
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/1/hand_landmarker.task")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        sys.exit(1)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    # Application state
    mode_idx = 0
    active_scale = PIXELS_PER_CM
    current_poly = []
    polygons = []
    circles = []
    auto_stroke = []
    history_stack = []
    measures = []
    writing_canvas = np.zeros((H, W, 3), dtype=np.uint8)
    prev_wx, prev_wy = None, None
    pinch_locked = False
    calib_active = False
    calib_pts = []
    status_msg = ""
    status_until = 0.0

    def set_status(msg, seconds=2.5):
        nonlocal status_msg, status_until
        status_msg = msg
        status_until = cv2.getTickCount() / cv2.getTickFrequency() + seconds

    def now_s():
        return cv2.getTickCount() / cv2.getTickFrequency()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    try:
        with HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("ERROR: Failed to read from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                if frame.shape[1] != W or frame.shape[0] != H:
                    frame = cv2.resize(frame, (W, H))

                canvas = build_live_canvas(frame)
                mode_name = MODES[mode_idx]

                # ---------------- Hand detection ---------------- #
                rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                detection = detector.detect(mp_image)

                hand_found = bool(detection.hand_landmarks)
                ix = iy = tx = ty = 0
                pinch_click = False
                drawing_posture = False

                if hand_found:
                    lm = detection.hand_landmarks[0]
                    wrist = get0(lm)
                    thumb_tip = get4(lm)
                    index_pip = get6(lm)
                    index_tip = get8(lm)
                    middle_pip = get10(lm)
                    middle_tip = get12(lm)

                    ix, iy = int(index_tip.x * W), int(index_tip.y * H)
                    tx, ty = int(thumb_tip.x * W), int(thumb_tip.y * H)

                    index_up = index_tip.y < index_pip.y
                    middle_up = middle_tip.y < middle_pip.y
                    drawing_posture = index_up and (middle_tip.y >= middle_pip.y)

                    # Pinch with hysteresis latch
                    pinch_dist = math.hypot(tx - ix, ty - iy)
                    is_pinched = pinch_dist < PINCH_THRESHOLD
                    if is_pinched and not pinch_locked:
                        pinch_click = True
                        pinch_locked = True
                    elif pinch_locked and pinch_dist > PINCH_THRESHOLD + PINCH_RELEASE_MARGIN:
                        pinch_locked = False
                else:
                    is_pinched = False
                    pinch_locked = False

                # ---------------- Calibration state ---------------- #
                if calib_active:
                    if hand_found and pinch_click:
                        calib_pts.append((ix, iy))
                        if len(calib_pts) == 2:
                            px_span = math.hypot(calib_pts[1][0] - calib_pts[0][0],
                                                 calib_pts[1][1] - calib_pts[0][1])
                            if px_span > 20:
                                active_scale = px_span / CARD_WIDTH_CM
                                set_status(f"Scale set: {active_scale:.1f} px/cm")
                            else:
                                set_status("Span too small - calibration cancelled")
                            calib_active = False
                            # keep points one more frame for the span line, then clear
                            span_pts = list(calib_pts)
                            calib_pts = []
                            cv2.line(canvas, span_pts[0], span_pts[1], COL_AMBER, 2, cv2.LINE_AA)

                    for p in calib_pts:
                        cv2.circle(canvas, p, 8, COL_AMBER, -1, cv2.LINE_AA)
                    if len(calib_pts) == 1 and hand_found:
                        cv2.line(canvas, calib_pts[0], (ix, iy), COL_AMBER, 2, cv2.LINE_AA)
                        draw_badge(canvas,
                                   f"{math.hypot(ix - calib_pts[0][0], iy - calib_pts[0][1]):.0f} px",
                                   ((ix + calib_pts[0][0]) / 2, (iy + calib_pts[0][1]) / 2 - 16),
                                   COL_AMBER, THEME_LIVE)

                # ---------------- Mode logic ---------------- #
                elif mode_name == "POLYGON":
                    prev_wx, prev_wy = None, None
                    if hand_found:
                        # Thumb-index guide
                        guide_col = COL_AMBER if is_pinched else COL_GUIDE
                        cv2.line(canvas, (tx, ty), (ix, iy), guide_col, 1, cv2.LINE_AA)

                        snapped = (len(current_poly) >= 3 and
                                   math.hypot(ix - current_poly[0][0],
                                              iy - current_poly[0][1]) < SNAP_RADIUS)

                        if pinch_click:
                            if snapped:
                                polygons.append(list(current_poly))
                                history_stack.append("POLY")
                                current_poly = []
                                snapped = False
                                set_status("Polygon closed")
                            else:
                                if (not current_poly or
                                        math.hypot(ix - current_poly[-1][0],
                                                   iy - current_poly[-1][1]) >= DUPLICATE_RADIUS):
                                    current_poly.append((ix, iy))
                    else:
                        snapped = False

                    # Render in-progress polygon
                    if current_poly:
                        for i in range(len(current_poly) - 1):
                            cv2.line(canvas, current_poly[i], current_poly[i + 1],
                                     COL_CYAN, 2, cv2.LINE_AA)
                        for p in current_poly:
                            cv2.circle(canvas, p, 5, COL_MINT, -1, cv2.LINE_AA)

                        if hand_found:
                            end_pt = current_poly[0] if snapped else (ix, iy)
                            cv2.line(canvas, current_poly[-1], end_pt, COL_CYAN, 1, cv2.LINE_AA)
                            seg_cm = calc_distance_cm(current_poly[-1], end_pt, active_scale)
                            mid = ((current_poly[-1][0] + end_pt[0]) / 2.0,
                                   (current_poly[-1][1] + end_pt[1]) / 2.0 - 16)
                            draw_badge(canvas, f"{seg_cm:.1f} cm", mid, COL_AMBER, THEME_LIVE)
                            if snapped:
                                cv2.circle(canvas, current_poly[0], 14, COL_AMBER, 2, cv2.LINE_AA)
                                draw_badge(canvas, "Pinch to Close",
                                           (current_poly[0][0], current_poly[0][1] - 32),
                                           COL_AMBER, THEME_LIVE)

                elif mode_name == "AUTO-SHAPE":
                    prev_wx, prev_wy = None, None
                    if hand_found and drawing_posture:
                        auto_stroke.append((ix, iy))
                    else:
                        if auto_stroke:
                            set_status(commit_auto_stroke(auto_stroke, polygons, circles,
                                                          history_stack))
                            auto_stroke = []
                    if len(auto_stroke) > 1:
                        cv2.polylines(canvas, [np.array(auto_stroke, dtype=np.int32).reshape(-1, 1, 2)],
                                      False, COL_MAGENTA, 3, cv2.LINE_AA)

                elif mode_name == "WRITE":
                    if hand_found and drawing_posture:
                        if prev_wx is not None:
                            cv2.line(writing_canvas, (prev_wx, prev_wy), (ix, iy),
                                     (255, 255, 255), 3, cv2.LINE_AA)
                        prev_wx, prev_wy = ix, iy
                    else:
                        prev_wx, prev_wy = None, None

                elif mode_name == "MEASURE":
                    prev_wx, prev_wy = None, None
                    exclude = None
                    if hand_found:
                        hand_pts = np.array([(int(p.x * W), int(p.y * H)) for p in lm], dtype=np.int32)
                        exclude = np.zeros((H, W), dtype=np.uint8)
                        cv2.fillConvexPoly(exclude, cv2.convexHull(hand_pts), 255)
                        exclude = cv2.dilate(exclude, np.ones((41, 41), np.uint8))
                    live_objs = detect_objects(frame, exclude)
                    for obj in live_objs:
                        draw_measure_box(canvas, obj, COL_AMBER, THEME_LIVE, active_scale)
                    if hand_found and pinch_click:
                        target = None
                        for obj in live_objs:  # largest first, so the last hit is the smallest
                            poly_f = obj.reshape(-1, 1, 2).astype(np.float32)
                            if cv2.pointPolygonTest(poly_f, (float(ix), float(iy)), False) >= 0:
                                target = obj
                        if target is not None:
                            measures.append([(int(p[0]), int(p[1])) for p in target])
                            history_stack.append("MEAS")
                            set_status("Measurement pinned")
                        else:
                            set_status("Pinch while pointing inside an object's box")

                # ---------------- Composite completed content ---------------- #
                render_shapes(canvas, polygons, circles, THEME_LIVE, active_scale, measures)
                ink_mask = writing_canvas.any(axis=2)
                canvas[ink_mask] = COL_WHITE

                # ---------------- Cursor ---------------- #
                if hand_found:
                    cur_col = COL_AMBER if is_pinched else (COL_MINT if drawing_posture else COL_CYAN)
                    cv2.circle(canvas, (ix, iy), 8, cur_col, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (ix, iy), 2, cur_col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (int(wrist.x * W), int(wrist.y * H)), 4,
                               COL_GUIDE, -1, cv2.LINE_AA)
                    if not calib_active and mode_name in ("AUTO-SHAPE", "WRITE"):
                        draw_badge(canvas, "PEN DOWN" if drawing_posture else "PEN UP",
                                   (ix + 62, iy - 26),
                                   COL_MINT if drawing_posture else COL_CYAN, THEME_LIVE)

                # ---------------- HUD & status ---------------- #
                draw_hud(canvas, mode_name, active_scale, calib_active, len(calib_pts))
                if status_msg and now_s() < status_until:
                    draw_badge(canvas, status_msg, (W // 2, HUD_HEIGHT + 24),
                               COL_AMBER, THEME_LIVE, 0.5)

                cv2.imshow(WINDOW_NAME, canvas)

                # ---------------- Keyboard ---------------- #
                key = cv2.waitKey(1) & 0xFF
                if key == 255:
                    continue
                k = chr(key).lower()

                if k == "q":
                    break
                elif k in ("m", "1", "2", "3", "4", "w"):
                    if k == "m":
                        mode_idx = (mode_idx + 1) % len(MODES)
                    elif k == "w":
                        mode_idx = MODES.index("WRITE")
                    else:
                        mode_idx = int(k) - 1
                    auto_stroke = []
                    prev_wx, prev_wy = None, None
                    calib_active = False
                    calib_pts = []
                    set_status(f"Mode: {MODES[mode_idx]}")
                elif k == "k":
                    calib_active = not calib_active
                    calib_pts = []
                    auto_stroke = []
                    prev_wx, prev_wy = None, None
                elif k == "z":
                    if current_poly:
                        current_poly.pop()
                    elif history_stack:
                        last = history_stack.pop()
                        if last == "POLY" and polygons:
                            polygons.pop()
                        elif last == "CIRCLE" and circles:
                            circles.pop()
                        elif last == "MEAS" and measures:
                            measures.pop()
                        set_status("Undo")
                elif k == "c":
                    current_poly = []
                    polygons = []
                    circles = []
                    measures = []
                    auto_stroke = []
                    history_stack = []
                    writing_canvas = np.zeros((H, W, 3), dtype=np.uint8)
                    prev_wx, prev_wy = None, None
                    set_status("Canvas cleared")
                elif k == "e":
                    writing_canvas = np.zeros((H, W, 3), dtype=np.uint8)
                    prev_wx, prev_wy = None, None
                    set_status("Handwriting erased")
                elif k == "s":
                    try:
                        fname = export_pdf(polygons, circles, writing_canvas, active_scale, measures)
                        print(f"Saved {fname}")
                        set_status(f"PDF saved: {fname}", 4.0)
                    except Exception as exc:  # keep the app alive on export failure
                        print(f"PDF export failed: {exc}")
                        set_status("PDF export failed (see console)", 4.0)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
