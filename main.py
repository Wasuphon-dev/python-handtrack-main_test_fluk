import cv2
import mediapipe as mp
import time
import math
import numpy as np

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
landmarker = HandLandmarker.create_from_options(options)

# --- Segmenter for GALAXY filter (mode 2) ---
segmenter = None
try:
    ImageSegmenter = mp.tasks.vision.ImageSegmenter
    ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
    seg_options = ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path='selfie_segmenter.tflite'),
        running_mode=VisionRunningMode.VIDEO,
        output_category_mask=True
    )
    segmenter = ImageSegmenter.create_from_options(seg_options)
except Exception as e:
    print("Segmenter ไม่พร้อม (selfie_segmenter.tflite):", e)

galaxy_bg = np.zeros((1080, 1920, 3), dtype=np.uint8)
galaxy_bg[:] = (30, 10, 40)
for _ in range(800):
    sx, sy = np.random.randint(0, 1920), np.random.randint(0, 1080)
    galaxy_bg[sy, sx] = (255, 255, 255)
for _ in range(100):
    sx, sy = np.random.randint(0, 1920), np.random.randint(0, 1080)
    cv2.circle(galaxy_bg, (sx, sy), np.random.randint(2, 6),
               (np.random.randint(150, 255), np.random.randint(100, 255), 255), -1)

cap = cv2.VideoCapture(0)
frame_count = 0
current_mode = 1

FILTERS = ["MONO", "DUAL-TONE", "PIXELATE", "INVERT", "SEPIA", "BLUR", "THERMAL", "SKETCH", "GLITCH", "NEON", "GALAXY"]
current_filter = 0
gesture_triggered = False


def is_open_hand(hand_lms, w, h):
    palm_ids = [0, 5, 9, 13, 17]
    palm_x = sum(hand_lms[i].x for i in palm_ids) / len(palm_ids)
    palm_y = sum(hand_lms[i].y for i in palm_ids) / len(palm_ids)
    tip_ids = [8, 12, 16, 20]
    mcp_ids = [5,  9, 13, 17]
    extended = 0
    for tip_id, mcp_id in zip(tip_ids, mcp_ids):
        tip = hand_lms[tip_id]
        mcp = hand_lms[mcp_id]
        tip_dist = math.hypot(tip.x - palm_x, tip.y - palm_y)
        mcp_dist = math.hypot(mcp.x - palm_x, mcp.y - palm_y)
        if tip_dist > mcp_dist * 1.5:
            extended += 1
    return extended >= 3

def get_palm_center(hand_lms, w, h):
    ids = [0, 5, 9, 13, 17]
    cx = int(sum(hand_lms[i].x for i in ids) / len(ids) * w)
    cy = int(sum(hand_lms[i].y for i in ids) / len(ids) * h)
    return cx, cy

def draw_fireball(img, cx, cy, t):
    h, w = img.shape[:2]
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    pulse = int(9 * np.sin(t * 0.18))
    r = 52 + pulse
    # Fire orb layers BGR: dark-red corona -> orange -> yellow -> white core
    cv2.circle(layer, (cx, cy), r + 32, (  0,  20, 150), -1)
    cv2.circle(layer, (cx, cy), r + 18, (  0,  80, 220), -1)
    cv2.circle(layer, (cx, cy), r +  4, (  0, 160, 255), -1)
    cv2.circle(layer, (cx, cy), r - 12, ( 20, 220, 255), -1)
    cv2.circle(layer, (cx, cy), r - 26, (160, 240, 255), -1)
    cv2.circle(layer, (cx, cy), r - 36, (220, 255, 255), -1)
    # Animated pulsing energy rings
    for i in range(3):
        ring_r = r + 22 + i * 20 + int(14 * abs(np.sin(t * 0.09 + i * 1.3)))
        brightness = max(0, 200 - i * 55 - int(abs(np.sin(t * 0.12 + i)) * 70))
        if brightness > 30:
            cv2.circle(layer, (cx, cy), ring_r, (0, brightness, min(255, brightness + 60)), 2)
    # Flying sparks — random each frame keeps them animated
    for _ in range(22):
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.randint(r, r + 60)
        sx, sy = int(cx + dist * np.cos(angle)), int(cy + dist * np.sin(angle))
        if 0 <= sx < w and 0 <= sy < h:
            sz = np.random.randint(2, 6)
            pick = np.random.random()
            color = (0, 255, 255) if pick < 0.4 else ((0, 165, 255) if pick < 0.75 else (0, 50, 255))
            cv2.circle(layer, (sx, sy), sz, color, -1)
    # Large blur = outer glow, small blur = crisp inner detail
    glow = cv2.add(cv2.GaussianBlur(layer, (45, 45), 0),
                   cv2.GaussianBlur(layer, (11, 11), 0))
    return cv2.add(img, cv2.add(glow, layer))

def draw_fist_skeleton(img, hand_lms, w, h):
    connections = [
        (0, 1),(1, 2),(2, 3),(3, 4),
        (0, 5),(5, 6),(6, 7),(7, 8),
        (5, 9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),
        (0,17)
    ]
    for a, b in connections:
        pa = (int(hand_lms[a].x * w), int(hand_lms[a].y * h))
        pb = (int(hand_lms[b].x * w), int(hand_lms[b].y * h))
        cv2.line(img, pa, pb, (60, 60, 60), 1)
    for i in range(21):
        cv2.circle(img, (int(hand_lms[i].x * w), int(hand_lms[i].y * h)), 3, (80, 80, 80), -1)

def apply_filter(roi, filter_name, x=0, y=0, mask_person=None, frame_galaxy=None):
    if filter_name == "MONO":
        return cv2.cvtColor(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif filter_name == "INVERT":
        return cv2.bitwise_not(roi)
    elif filter_name == "BLUR":
        return cv2.GaussianBlur(roi, (25, 25), 0)
    elif filter_name == "SEPIA":
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        return np.clip(cv2.transform(roi, kernel), 0, 255).astype(np.uint8)
    elif filter_name == "DUAL-TONE":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mask_c = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        out = np.zeros_like(roi)
        out[mask_c == 255] = [0, 165, 255]
        out[mask_c == 0]   = [147, 20, 255]
        return out
    elif filter_name == "PIXELATE":
        hr, wr = roi.shape[:2]
        if hr > 10 and wr > 10:
            small = cv2.resize(roi, (wr//10, hr//10), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(small, (wr, hr), interpolation=cv2.INTER_NEAREST)
    elif filter_name == "THERMAL":
        return cv2.applyColorMap(roi, cv2.COLORMAP_JET)
    elif filter_name == "SKETCH":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(cv2.bitwise_not(gray), (21, 21), 0)
        return cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)
    elif filter_name == "GLITCH":
        hr, wr = roi.shape[:2]
        shift = max(5, wr // 20)
        out = roi.copy()
        if wr > shift:
            out[:, :-shift, 2] = roi[:, shift:,  2]
            out[:, shift:,  0] = roi[:, :-shift, 0]
        return out
    elif filter_name == "NEON":
        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        out   = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        out[np.where((out == [255, 255, 255]).all(axis=2))] = [255, 255, 0]
        return cv2.dilate(out, np.ones((3, 3), np.uint8), iterations=1)
    elif filter_name == "GALAXY" and mask_person is not None and frame_galaxy is not None:
        bh, bw = roi.shape[:2]
        out = roi.copy()
        bg  = (mask_person[y:y+bh, x:x+bw] == 0)
        out[bg] = frame_galaxy[y:y+bh, x:x+bw][bg]
        return out
    return roi


MODE_NAMES = {1: "MODE 1: Hand Power", 2: "MODE 2: Portal Filter"}

print("กล้องเปิด | กด 1 = Fireball | กด 2 = Portal Filter | Q = ออก")

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w = img.shape[:2]

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    timestamp_ms = time.time_ns() // 1_000_000
    results = landmarker.detect_for_video(mp_image, timestamp_ms)

    if current_mode == 1:
        # ---- MODE 1: Fireball ----
        if results.hand_landmarks:
            for hand_lms in results.hand_landmarks:
                if is_open_hand(hand_lms, w, h):
                    cx, cy = get_palm_center(hand_lms, w, h)
                    img = draw_fireball(img, cx, cy, frame_count)
                    cv2.putText(img, "FIRE!", (cx - 20, cy - 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                else:
                    draw_fist_skeleton(img, hand_lms, w, h)
        cv2.putText(img, "Open = Fireball  |  Fist = Nothing",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

    else:
        # ---- MODE 2: Portal Filter ----
        filter_name  = FILTERS[current_filter]
        frame_galaxy = galaxy_bg[:h, :w]
        mask_person  = None
        if filter_name == "GALAXY" and segmenter is not None:
            seg_result = segmenter.segment_for_video(mp_image, timestamp_ms)
            if seg_result.category_mask is not None:
                mask_person = seg_result.category_mask.numpy_view()
                if mask_person.shape != (h, w):
                    mask_person = cv2.resize(mask_person, (w, h), interpolation=cv2.INTER_NEAREST)

        pts_portal = []
        change_filter = False
        if results.hand_landmarks:
            if len(results.hand_landmarks) >= 2:
                i0 = results.hand_landmarks[0][8]
                i1 = results.hand_landmarks[1][8]
                if math.hypot((i0.x-i1.x)*w, (i0.y-i1.y)*h) < 40:
                    change_filter = True
            for hand_lms in results.hand_landmarks:
                th, pk = hand_lms[4], hand_lms[20]
                if math.hypot((th.x-pk.x)*w, (th.y-pk.y)*h) < 40:
                    change_filter = True
            if change_filter:
                if not gesture_triggered:
                    current_filter = (current_filter + 1) % len(FILTERS)
                    gesture_triggered = True
            else:
                gesture_triggered = False

            for hand_lms in results.hand_landmarks:
                for lm_id, lm in enumerate(hand_lms):
                    if lm_id in [4, 8]:
                        pts_portal.append([int(lm.x * w), int(lm.y * h)])
                        cv2.circle(img, pts_portal[-1], 8, (255, 255, 0), cv2.FILLED)

            if len(pts_portal) == 4:
                pts_portal.sort(key=lambda p: p[1])
                top_pts    = sorted(pts_portal[:2], key=lambda p: p[0])
                bottom_pts = sorted(pts_portal[2:], key=lambda p: p[0])
                poly_pts = np.array([top_pts[0], top_pts[1],
                                     bottom_pts[1], bottom_pts[0]], dtype=np.int32)
                bx, by, bw, bh = cv2.boundingRect(poly_pts)
                bx, by = max(0, bx), max(0, by)
                bw, bh = min(w - bx, bw), min(h - by, bh)
                if bw > 0 and bh > 0:
                    roi = img[by:by+bh, bx:bx+bw].copy()
                    filtered_roi = apply_filter(roi, filter_name, bx, by, mask_person, frame_galaxy)
                    poly_mask = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.fillPoly(poly_mask, [poly_pts - [bx, by]], 255)
                    mask_3ch = cv2.cvtColor(poly_mask, cv2.COLOR_GRAY2BGR)
                    img[by:by+bh, bx:bx+bw] = np.where(mask_3ch == 255, filtered_roi, roi)
                    cv2.polylines(img, [poly_pts], True, (255, 255, 255), 2)
                    for i in range(4):
                        ep1, ep2 = poly_pts[i], poly_pts[(i+1) % 4]
                        for _ in range(5):
                            a  = np.random.random()
                            gx = int(ep1[0]*a + ep2[0]*(1-a)) + np.random.randint(-15, 15)
                            gy = int(ep1[1]*a + ep2[1]*(1-a)) + np.random.randint(-15, 15)
                            cv2.circle(img, (gx, gy), np.random.randint(1, 4), (0, 255, 255), -1)
                    cv2.putText(img, f"PORTAL: {filter_name}",
                                (top_pts[0][0], top_pts[0][1] - 10),
                                cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 255), 2)

        cv2.putText(img, f"Filter: {filter_name}  (Thumb+Pinky = Change)",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Mode indicator (top bar)
    cv2.putText(img, f"{MODE_NAMES[current_mode]}  |  Press 1/2 to switch  |  Q=Quit",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 2)

    cv2.imshow('Hand Power', img)
    frame_count += 1

    key = cv2.waitKey(1) & 0xFF
    if   key == ord('q'):
        break
    elif key == ord('1'):
        current_mode = 1
    elif key == ord('2'):
        current_mode = 2

cap.release()
cv2.destroyAllWindows()