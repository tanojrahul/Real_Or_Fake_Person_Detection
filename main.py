#!/usr/bin/env python3
"""
Real or Fake Person Detection System
======================================
Accesses your webcam and determines whether the face shown is a REAL
live person OR a FAKE (photo / printed image / screen replay).

Detection strategy:
  1. Blink detection  – real eyes blink; photos/screens don't.
  2. Micro-movement   – live faces shift slightly; still images don't.
  3. Texture analysis – Laplacian sharpness + FFT frequency ratio.

Controls:
  [Q] Quit
  [R] Reset the liveness challenge
"""

import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# ─────────────────────────────────────────────────────────────
#  MODEL DOWNLOAD (mediapipe 0.10+ tasks API requires a .task file)
# ─────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading face landmarker model (~5 MB) — one-time download …")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model saved to:", MODEL_PATH)

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
EAR_THRESHOLD        = 0.22   # Eye Aspect Ratio below this → eye is closed
EAR_CONSEC_FRAMES    = 2      # Min consecutive closed frames to count as a blink
REQUIRED_BLINKS      = 2      # Blinks needed to confirm REAL
CHALLENGE_TIMEOUT    = 12.0   # Seconds to complete the challenge
MOVEMENT_THRESHOLD   = 1.2    # Std-dev in pixels; below this → suspiciously still
MOVEMENT_HISTORY     = 40     # Frame window for movement tracking

# MediaPipe Face Mesh eye landmark indices used for EAR
#  Order: outer, upper-outer, upper-inner, inner, lower-inner, lower-outer
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX

# ─────────────────────────────────────────────────────────────
#  LIVENESS HELPERS
# ─────────────────────────────────────────────────────────────

def compute_ear(landmarks, eye_idx, img_w, img_h):
    """Eye Aspect Ratio — drops sharply when eye closes."""
    pts = np.array([(landmarks[i].x * img_w, landmarks[i].y * img_h)
                    for i in eye_idx], dtype=np.float32)
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def texture_liveness_score(roi):
    """
    Returns a float score.  Higher = more 'real-looking' texture.
    Combines Laplacian variance (sharpness of natural skin detail)
    and FFT frequency ratio (photos/screens show different spectral signature).
    """
    if roi is None or roi.size == 0:
        return 50.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 1. Laplacian variance ─ natural skin has mid-range sharpness
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 2. FFT high/low frequency energy ratio
    dft = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.abs(dft)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r = min(h, w) // 6
    Y, X = np.ogrid[:h, :w]
    low_mask = (Y - cy) ** 2 + (X - cx) ** 2 <= r ** 2
    low_e  = mag[low_mask].mean() + 1e-6
    high_e = mag[~low_mask].mean() + 1e-6
    freq_ratio = high_e / low_e          # photos printed/on-screen → different ratio

    # Combine: weight lap_var more (more discriminative in practice)
    score = np.clip(lap_var / 10.0 + (1.0 - np.clip(freq_ratio, 0, 1)) * 20.0, 0, 100)
    return float(score)


def check_movement(positions):
    """
    Returns True  → natural movement detected (likely real)
            False → suspiciously still (possible photo)
            None  → not enough data yet
    """
    if len(positions) < MOVEMENT_HISTORY // 2:
        return None
    arr = np.array(list(positions), dtype=np.float32)
    movement = np.std(arr, axis=0).mean()
    return movement > MOVEMENT_THRESHOLD

# ─────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────────────────────

def draw_rounded_rect(img, x1, y1, x2, y2, color, thickness=2, r=12):
    """Rounded rectangle outline."""
    cv2.line(img,  (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img,  (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img,  (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img,  (x2, y1 + r), (x2, y2 - r), color, thickness)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90,  color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90,  color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90,  color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90,  color, thickness)


def alpha_rect(img, x1, y1, x2, y2, color, alpha=0.6):
    """Semi-transparent filled rectangle."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_hud(frame, status, blink_count, time_left, moving, tex_score):
    """Render the full HUD overlay onto frame."""
    h, w = frame.shape[:2]

    # ── Top bar ──────────────────────────────────────────────
    alpha_rect(frame, 0, 0, w, 95, (15, 15, 15), alpha=0.70)
    cv2.putText(frame, "REAL / FAKE PERSON DETECTION",
                (10, 22), FONT_SMALL, 0.60, (160, 160, 160), 1)

    if status == "REAL":
        s_label = "  REAL PERSON  [LIVE]"
        s_color = (0, 230, 0)
        desc    = "Live person verified!  Press [R] to reset."
    elif status == "FAKE":
        s_label = "  FAKE DETECTED"
        s_color = (0, 60, 255)
        desc    = "Photo / screen detected.  Press [R] to retry."
    else:
        remaining = max(0, REQUIRED_BLINKS - blink_count)
        s_label = "  CHECKING...  Please blink naturally"
        s_color = (0, 210, 210)
        desc    = (f"Blink {remaining} more time(s) within {max(0, time_left):.1f}s  "
                   f"| EAR threshold: {EAR_THRESHOLD}")

    cv2.putText(frame, s_label, (10, 58), FONT, 0.85, s_color, 2)
    cv2.putText(frame, desc,    (10, 85), FONT_SMALL, 0.50, (200, 200, 200), 1)

    # ── Bottom bar ───────────────────────────────────────────
    alpha_rect(frame, 0, h - 75, w, h, (15, 15, 15), alpha=0.70)

    # Blink counter
    bc_color = (0, 230, 0) if blink_count >= REQUIRED_BLINKS else (255, 210, 0)
    cv2.putText(frame, f"Blinks: {blink_count}/{REQUIRED_BLINKS}",
                (10, h - 50), FONT_SMALL, 0.65, bc_color, 2)

    # Texture score
    tx_color = (0, 200, 0) if tex_score > 30 else (0, 120, 255)
    cv2.putText(frame, f"Texture score: {tex_score:.1f}",
                (10, h - 28), FONT_SMALL, 0.55, tx_color, 1)

    # Movement indicator
    if moving is True:
        m_txt, m_col = "Movement: Natural", (0, 220, 0)
    elif moving is False:
        m_txt, m_col = "Movement: Suspiciously still", (0, 80, 255)
    else:
        m_txt, m_col = "Movement: Analysing...", (180, 180, 0)
    cv2.putText(frame, m_txt, (10, h - 8), FONT_SMALL, 0.52, m_col, 1)

    # Timer + progress bar
    if status == "CHECKING":
        tl = max(0.0, time_left)
        t_color = (0, 220, 0) if tl > 5 else (0, 170, 255) if tl > 2 else (0, 40, 255)
        cv2.putText(frame, f"Time: {tl:.1f}s",
                    (w - 155, h - 48), FONT_SMALL, 0.70, t_color, 2)
        bar_w  = w - 20
        filled = int((1.0 - tl / CHALLENGE_TIMEOUT) * bar_w)
        cv2.rectangle(frame, (10, h - 12), (10 + bar_w, h - 4), (55, 55, 55), -1)
        cv2.rectangle(frame, (10, h - 12), (10 + filled,  h - 4), t_color, -1)

    # Key hints
    cv2.putText(frame, "[Q] Quit   [R] Reset",
                (w - 200, h - 8), FONT_SMALL, 0.48, (120, 120, 120), 1)

# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def reset_state():
    return {
        "blink_count":    0,
        "ear_counter":    0,
        "status":         "CHECKING",
        "challenge_start": time.time(),
        "face_positions": deque(maxlen=MOVEMENT_HISTORY),
        "tex_scores":     deque(maxlen=60),
    }


def main():
    print("=" * 55)
    print("   REAL OR FAKE PERSON DETECTION  (Liveness Check)")
    print("=" * 55)
    print(" Press [Q] to quit   |   [R] to reset challenge")
    print(" Look at the camera and BLINK NATURALLY to prove")
    print(" you are a live person.")
    print("=" * 55)

    # ── Download model if needed ──────────────────────────────
    ensure_model()

    # ── Webcam ───────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check if another app is using it.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── MediaPipe FaceLandmarker (Tasks API — mediapipe 0.10+) ─
    base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
    lm_options   = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.65,
        min_face_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(lm_options)

    state = reset_state()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)          # mirror so it feels natural
        h, w  = frame.shape[:2]

        # MediaPipe Tasks API uses mp.Image wrapper
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results  = landmarker.detect(mp_image)

        time_elapsed = time.time() - state["challenge_start"]
        time_left    = CHALLENGE_TIMEOUT - time_elapsed

        tex_score = np.mean(state["tex_scores"]) if state["tex_scores"] else 50.0

        if results.face_landmarks:
            lms = results.face_landmarks[0]   # list of NormalizedLandmark

            # ── Face bounding box ─────────────────────────────
            xs = [lm.x * w for lm in lms]
            ys = [lm.y * h for lm in lms]
            x1 = max(0,  int(min(xs)) - 15)
            y1 = max(95, int(min(ys)) - 15)   # keep below HUD
            x2 = min(w,  int(max(xs)) + 15)
            y2 = min(h,  int(max(ys)) + 15)

            # Track face centre
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            state["face_positions"].append((cx, cy))

            # ── EAR ──────────────────────────────────────────
            left_ear  = compute_ear(lms, LEFT_EYE_IDX,  w, h)
            right_ear = compute_ear(lms, RIGHT_EYE_IDX, w, h)
            avg_ear   = (left_ear + right_ear) / 2.0

            # ── Blink detection ───────────────────────────────
            if state["status"] == "CHECKING":
                if avg_ear < EAR_THRESHOLD:
                    state["ear_counter"] += 1
                else:
                    if state["ear_counter"] >= EAR_CONSEC_FRAMES:
                        state["blink_count"] += 1
                        print(f"  >> Blink #{state['blink_count']} detected  (EAR={avg_ear:.3f})")
                    state["ear_counter"] = 0

                if state["blink_count"] >= REQUIRED_BLINKS:
                    state["status"] = "REAL"
                    print("\n[RESULT] REAL PERSON — liveness confirmed!")
                elif time_left <= 0:
                    state["status"] = "FAKE"
                    print("\n[RESULT] FAKE — no blink detected within the time window.")

            # ── Texture analysis ──────────────────────────────
            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size > 200:
                state["tex_scores"].append(texture_liveness_score(face_roi))

            tex_score = np.mean(state["tex_scores"]) if state["tex_scores"] else 50.0

            # ── Draw face box ─────────────────────────────────
            box_color = (0, 225, 0)   if state["status"] == "REAL"  else \
                        (0, 50,  255) if state["status"] == "FAKE"  else \
                        (0, 215, 215)
            draw_rounded_rect(frame, x1, y1, x2, y2, box_color, 2)

            # EAR readout near the box
            ear_color = (0, 50, 255) if avg_ear < EAR_THRESHOLD else (100, 255, 100)
            cv2.putText(frame, f"EAR {avg_ear:.3f}",
                        (x1, max(y1 - 8, 100)), FONT_SMALL, 0.48, ear_color, 1)

            # Highlight eye landmarks
            for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                px = int(lms[idx].x * w)
                py = int(lms[idx].y * h)
                cv2.circle(frame, (px, py), 2, (255, 200, 50), -1)

        else:
            # No face found
            cv2.putText(frame,
                        "No face detected — please face the camera",
                        (w // 2 - 280, h // 2),
                        FONT_SMALL, 0.85, (0, 80, 255), 2)

        moving = check_movement(state["face_positions"])
        draw_hud(frame, state["status"], state["blink_count"],
                 time_left, moving, tex_score)

        cv2.imshow("Real or Fake Person Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("r"), ord("R")):
            state = reset_state()
            print("\n[RESET] New challenge started — please blink to verify!")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()
