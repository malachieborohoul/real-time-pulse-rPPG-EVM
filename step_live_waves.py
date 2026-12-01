import time
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

WINDOW_SECONDS = 10


def analyze(times, greens):
    t = np.array(times)
    green = np.array(greens)

    duration = t[-1] - t[0]
    if duration < 5:
        return None                       # not enough data yet

    fs = (len(t) - 1) / duration

    print(f"{fs} fps")
    signal = green - green.mean()

    b, a = butter(3, [0.7, 4.0], btype="band", fs=fs)
    filtered = filtfilt(b, a, signal)

    min_gap = max(1, int(fs * 60 / 150))
    peaks, _ = find_peaks(filtered, distance=min_gap, prominence=0.3 * filtered.std())

    bpm = None
    if len(peaks) >= 3:
        bpm = 60 / np.median(np.diff(t[peaks]))
    return bpm, filtered, peaks           # NEW: also give back the wave and the peaks


def draw_wave(values, peaks, title, color, width=640, height=150):
    img = np.zeros((height, width, 3), dtype=np.uint8)        # black picture
    cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    if len(values) < 2:
        return img
    v = np.asarray(values, dtype=float)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-9:
        return img
    x = np.linspace(0, width - 1, len(v))                      # left to right
    y = (height - 10) - (v - lo) / (hi - lo) * (height - 40)   # bigger value = higher up
    points = np.column_stack([x, y]).astype(np.int32)
    cv2.polylines(img, [points], False, color, 2)
    for p in peaks:
        cv2.circle(img, (int(x[p]), int(y[p])), 5, (0, 0, 255), -1)   # red dot on each beat
    return img


cap = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)

times = deque()
greens = deque()
last_calc = time.time()
bpm = None

while True:
    ok, frame = cap.read()
    if not ok:
        break

    h, w = frame.shape[:2]
    now = time.time()
    result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        face_w = x_max - x_min
        face_h = y_max - y_min

        top = max(0, int(y_min))
        bottom = min(h, int(y_min + 0.30 * face_h))
        left = max(0, int(x_min + 0.32 * face_w))
        right = min(w, int(x_max - 0.32 * face_w))
        roi = frame[top:bottom, left:right]

        if roi.size > 0:
            if times and now - times[-1] > 1:
                times.clear()
                greens.clear()
            times.append(now)
            greens.append(cv2.mean(roi)[1])
            cv2.rectangle(frame, (left, top), (right, bottom), (80, 200, 200), 2)

    while times and times[0] < now - WINDOW_SECONDS:
        times.popleft()
        greens.popleft()

    face_is_fresh = len(times) > 0 and now - times[-1] < 1

    filtered, peaks = [], []                                  
    if face_is_fresh:
        analysis = analyze(times, greens)
        if analysis is not None:
            new_bpm, filtered, peaks = analysis
            if now - last_calc >= 1:                          # number on screen: once per second
                last_calc = now
                bpm = new_bpm
        elif now - last_calc >= 1:
            last_calc = now
            bpm = None
    else:
        bpm = None

    if not face_is_fresh:
        text = "no face"
    elif bpm is None:
        text = "measuring..."
    else:
        text = f"pulse: {bpm:.0f} bpm"

    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)

    print(text)
    cv2.imshow("live pulse", frame)

    raw = np.array(greens) - np.mean(greens) if len(greens) > 1 else []        # NEW: wave window
    # top_panel = draw_wave(raw, [], "raw green (what the camera sees)", (80, 220, 80))
    # bottom_panel = draw_wave(filtered, peaks, "filtered (heartbeat), red dot = beat", (255, 200, 80))
    # cv2.imshow("waves", np.vstack([top_panel, bottom_panel]))

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()