"""
Live pulse app + recorder, for comparing with a smartwatch.

What it does:
- Same pulse measurement as step7b4_waves.py (forehead, filter, beats, pulse).
- Also SAVES every frame's time and red/green/blue values to a CSV file,
  so median, mean and counting can be tested later on the same recording.
- Shows the elapsed time on screen, so you can write down the watch's
  number together with the time.
- Press "m" each time you read a number on the watch: the time is saved
  as a mark. Press "q" to stop.
"""
import csv
import time
from collections import deque
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

# ---------- settings (the "magic numbers", now with names) ----------
WINDOW_SECONDS = 10        # length of the memory used for the pulse
MIN_SECONDS = 5            # do not compute a pulse with less data than this
MIN_BPM = 42               # slowest heart rate we expect
MAX_BPM = 150              # fastest heart rate we expect (time rule of find_peaks)
LOW_HZ = 0.7               # filter lower edge (0.7 Hz = 42 bpm)
HIGH_HZ = 4.0              # filter upper edge (4 Hz = 240 bpm)
FILTER_ORDER = 3           # steepness of the band-pass filter
PROMINENCE_FACTOR = 0.3    # a top must stick out by 30% of the wave's typical size
MIN_BEATS = 3              # need at least this many beats (2 gaps) for a pulse
FACE_LOST_SECONDS = 1      # gap after which the memory is reset
SECONDS_PER_MINUTE = 60

# forehead box, as a share of the whole face box
FOREHEAD_HEIGHT = 0.30     # top 30% of the face height
FOREHEAD_SIDE_CUT = 0.32   # cut 32% off each side


def analyze(times, greens):
    t = np.array(times)
    green = np.array(greens)

    duration = t[-1] - t[0]
    if duration < MIN_SECONDS:
        return None

    fs = (len(t) - 1) / duration                      # dots per second
    signal = green - green.mean()                     # remove the DC component

    b, a = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="band", fs=fs)
    filtered = filtfilt(b, a, signal)

    min_gap = max(1, int(fs * SECONDS_PER_MINUTE / MAX_BPM))
    peaks, _ = find_peaks(filtered, distance=min_gap,
                          prominence=PROMINENCE_FACTOR * filtered.std())

    bpm = None
    if len(peaks) >= MIN_BEATS:
        bpm = SECONDS_PER_MINUTE / np.median(np.diff(t[peaks]))
    return bpm, filtered, peaks


# ---------- files ----------
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
data_name = f"recording_{stamp}.csv"
marks_name = f"recording_{stamp}_marks.csv"
data_file = open(data_name, "w", newline="")
data = csv.writer(data_file)
data.writerow(["time_s", "red", "green", "blue", "app_bpm"])
marks = []

# ---------- camera ----------
cap = cv2.VideoCapture("")
cap.set(cv2.CAP_PROP_FPS, 30)                         # ask the camera for 30 fps
print("camera says its fps is:", cap.get(cv2.CAP_PROP_FPS))
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)

times = deque()
greens = deque()
last_calc = time.time()
bpm = None
start = time.time()
frames_total = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frames_total += 1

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
        bottom = min(h, int(y_min + FOREHEAD_HEIGHT * face_h))
        left = max(0, int(x_min + FOREHEAD_SIDE_CUT * face_w))
        right = min(w, int(x_max - FOREHEAD_SIDE_CUT * face_w))
        roi = frame[top:bottom, left:right]

        if roi.size > 0:
            if times and now - times[-1] > FACE_LOST_SECONDS:
                times.clear()
                greens.clear()
            blue_mean, green_mean, red_mean = cv2.mean(roi)[:3]   # OpenCV order: blue, green, red
            times.append(now)
            greens.append(green_mean)
            data.writerow([f"{now - start:.4f}", f"{red_mean:.4f}", f"{green_mean:.4f}",
                           f"{blue_mean:.4f}", "" if bpm is None else f"{bpm:.1f}"])
            cv2.rectangle(frame, (left, top), (right, bottom), (80, 200, 200), 2)

    while times and now - times[0] > WINDOW_SECONDS:
        times.popleft()
        greens.popleft()

    face_is_fresh = len(times) > 0 and now - times[-1] < FACE_LOST_SECONDS

    if face_is_fresh:
        analysis = analyze(times, greens)
        new_bpm = analysis[0] if analysis is not None else None
    else:
        new_bpm = None
    if not face_is_fresh:
        bpm = None
    elif now - last_calc >= 1:                                     # update once per second
        last_calc = now
        bpm = new_bpm

    if not face_is_fresh:
        text = "no face"
    elif bpm is None:
        text = "measuring..."
    else:
        text = f"pulse: {bpm:.0f} bpm"

    elapsed = now - start
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(frame, f"time: {elapsed:5.1f} s   marks: {len(marks)}   (m = mark, q = quit)",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("live pulse + recording", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("m"):
        marks.append(round(elapsed, 2))
        print(f"mark {len(marks)} at {elapsed:.1f} s  -> write down the watch's number")
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
data_file.close()

with open(marks_name, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["mark", "time_s", "watch_bpm"])
    for i, m in enumerate(marks, start=1):
        writer.writerow([i, m, ""])                  # fill in the watch numbers afterwards

duration = time.time() - start
print(f"saved {data_name} and {marks_name}")
print(f"{frames_total} frames in {duration:.1f} s = {frames_total / duration:.1f} frames per second (whole program)")
