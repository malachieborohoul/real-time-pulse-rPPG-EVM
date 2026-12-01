import time
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

WINDOW_SECONDS = 10


def estimate_bpm(times, greens):
    t = np.array(times)
    green = np.array(greens)

    duration = t[-1] - t[0]
    if duration < 5:
        return None                       # not enough data yet

    fs = (len(t) - 1) / duration
    signal = green - green.mean()

    b, a = butter(3, [0.7, 4.0], btype="band", fs=fs)
    filtered = filtfilt(b, a, signal)

    min_gap = max(1, int(fs * 60 / 150))
    peaks, _ = find_peaks(filtered, distance=min_gap, prominence=0.3 * filtered.std())
    if len(peaks) < 3:
        return None                       # too few beats to trust

    gaps = np.diff(t[peaks])
    return 60 / np.median(gaps)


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
            if times and now - times[-1] > 1:     # NEW 1: a hole in the data, start fresh
                times.clear()
                greens.clear()
            times.append(now)
            greens.append(cv2.mean(roi)[1])
            cv2.rectangle(frame, (left, top), (right, bottom), (80, 200, 200), 2)

    while times and times[0] < now - WINDOW_SECONDS:   # NEW 2: trim runs on every frame
        times.popleft()
        greens.popleft()

    face_is_fresh = len(times) > 0 and now - times[-1] < 1    # NEW 3: is the newest value recent?

    if now - last_calc >= 1:                                  # NEW 4: once per second
        last_calc = now
        bpm = estimate_bpm(times, greens) if face_is_fresh else None

    if not face_is_fresh:
        text = "no face"
    elif bpm is None:
        text = "measuring..."
    else:
        text = f"pulse: {bpm:.0f} bpm"

    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.imshow("live pulse", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()