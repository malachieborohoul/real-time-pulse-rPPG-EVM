"""
Live pulse app, version 2 (the upgraded method tested on UBFC-rPPG).

What changed compared with the first app:
  1. Skin region: forehead + both cheeks, drawn from MediaPipe points
     (instead of a box on the forehead).
  2. Signal: POS, which mixes red, green and blue so that changes caused by
     light and movement cancel out (instead of green only).
  3. Pulse: the strongest rhythm in the last 10 seconds
     (instead of counting peaks one by one).

It still records everything to a CSV file, and "m" still saves a mark,
so you can compare with your smartwatch.  Press "q" to stop.
"""
import csv
import sys
import time
from collections import deque
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, sosfiltfilt

# ---------- settings ----------
WINDOW_SECONDS = 10          # memory used for the pulse
MIN_SECONDS = 5              # do not compute a pulse with less data than this
LOW_HZ, HIGH_HZ = 0.7, 4.0   # 42 to 240 bpm: the wide human range, same for everyone
FILTER_ORDER = 3
POS_WINDOW_SECONDS = 1.6     # short window used inside POS
FACE_LOST_SECONDS = 1        # gap after which the memory is reset
UPDATE_SECONDS = 1           # how often the pulse on screen is updated
SECONDS_PER_MINUTE = 60

# MediaPipe Face Mesh point numbers for the skin regions
FOREHEAD = [109, 10, 338, 337, 336, 9, 107, 108]
LEFT_CHEEK = [117, 118, 101, 36, 205, 187, 123]
RIGHT_CHEEK = [346, 347, 330, 266, 425, 411, 352]


def pos_signal(rgb, fs):
    """POS: mix the three colours so that changes shared by all colours cancel."""
    n = rgb.shape[1]
    win = max(2, int(POS_WINDOW_SECONDS * fs))
    out = np.zeros(n)
    project = np.array([[0, 1, -1], [-2, 1, 1]])
    for end in range(win, n + 1):
        chunk = rgb[:, end - win:end]
        chunk = chunk / chunk.mean(axis=1, keepdims=True)    # divide each colour by its average
        s = project @ chunk
        h = s[0] + (s[0].std() / (s[1].std() + 1e-12)) * s[1]
        out[end - win:end] += h - h.mean()
    return out


def analyze(times, rgbs):
    """Return (bpm, signal quality 0-1, filtered wave) or None if not enough data."""
    t = np.array(times)
    duration = t[-1] - t[0]
    if duration < MIN_SECONDS:
        return None
    fs = (len(t) - 1) / duration                          # frames per second
    grid = np.arange(t[0], t[-1], 1 / fs)                 # even time steps
    rgb = np.array(rgbs).T                                # 3 rows: red, green, blue
    rgb = np.vstack([np.interp(grid, t, c) for c in rgb])

    signal = pos_signal(rgb, fs)
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="band", fs=fs, output="sos")
    wave = sosfiltfilt(sos, signal - signal.mean())

    # strongest rhythm between 42 and 240 bpm
    n = 16 * len(wave)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    power = np.abs(np.fft.rfft(wave * np.hanning(len(wave)), n)) ** 2
    inside = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    best = freqs[inside][power[inside].argmax()]
    bpm = SECONDS_PER_MINUTE * best

    # signal quality: share of the power that sits close to the chosen rhythm
    near = inside & (np.abs(freqs - best) <= 0.1)         # within about +/- 6 bpm
    quality = power[near].sum() / power[inside].sum()
    return bpm, quality, wave


def draw_wave(wave, width=400, height=120):
    """Small picture of the filtered wave, drawn with OpenCV."""
    img = np.full((height, width, 3), 30, dtype=np.uint8)
    if wave is None or len(wave) < 2:
        return img
    w = (wave - wave.min()) / (wave.max() - wave.min() + 1e-12)
    xs = np.linspace(0, width - 1, len(w)).astype(int)
    ys = (height - 10 - w * (height - 20)).astype(int)
    cv2.polylines(img, [np.column_stack([xs, ys]).astype(np.int32)], False, (80, 220, 80), 2)
    return img


def points(lm, ids, w, h):
    return np.array([[int(lm[i].x * w), int(lm[i].y * h)] for i in ids], dtype=np.int32)


# ---------- files ----------
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
data_name = f"v2_recording_{stamp}.csv"
marks_name = f"v2_recording_{stamp}_marks.csv"
data_file = open(data_name, "w", newline="")
data = csv.writer(data_file)
data.writerow(["time_s", "red", "green", "blue", "app_bpm", "quality"])
marks = []

# ---------- camera ----------
if sys.platform.startswith("win"):
    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)          # faster camera start on Windows
else:
    cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)

times, rgbs = deque(), deque()
bpm, quality, wave = None, None, None
last_update = time.time()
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
        lm = result.multi_face_landmarks[0].landmark
        regions = [points(lm, FOREHEAD, w, h), points(lm, LEFT_CHEEK, w, h), points(lm, RIGHT_CHEEK, w, h)]
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in regions:
            cv2.fillPoly(mask, [poly], 255)
        if mask.any():
            if times and now - times[-1] > FACE_LOST_SECONDS:     # face was lost: start again
                times.clear()
                rgbs.clear()
            blue, green, red = cv2.mean(frame, mask=mask)[:3]       # OpenCV order: B, G, R
            times.append(now)
            rgbs.append((red, green, blue))
            data.writerow([f"{now - start:.4f}", f"{red:.4f}", f"{green:.4f}", f"{blue:.4f}",
                           "" if bpm is None else f"{bpm:.1f}",
                           "" if quality is None else f"{quality:.2f}"])
            cv2.polylines(frame, regions, True, (80, 200, 200), 2)

    while times and now - times[0] > WINDOW_SECONDS:                # keep only the last 10 s
        times.popleft()
        rgbs.popleft()

    face_is_fresh = len(times) > 0 and now - times[-1] < FACE_LOST_SECONDS
    if not face_is_fresh:
        bpm, quality, wave = None, None, None
    elif now - last_update >= UPDATE_SECONDS:
        last_update = now
        analysis = analyze(times, rgbs)
        if analysis is not None:
            bpm, quality, wave = analysis

    # ---------- display ----------
    if not face_is_fresh:
        text = "no face"
    elif bpm is None:
        text = "measuring..."
    else:
        text = f"pulse: {bpm:.0f} bpm"
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    if quality is not None:
        label = "good" if quality >= 0.5 else "weak"
        # cv2.putText(frame, f"signal: {label} ({quality:.0%})", (10, 75),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    elapsed = now - start
    cv2.putText(frame, f"time: {elapsed:5.1f} s   marks: {len(marks)}   (m = mark, q = quit)",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("live pulse v2", frame)
    # cv2.imshow("pulse wave (POS, last 10 s)", draw_wave(wave))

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
        writer.writerow([i, m, ""])
duration = time.time() - start
print(f"saved {data_name} and {marks_name}")
print(f"{frames_total} frames in {duration:.1f} s = {frames_total / duration:.1f} frames per second")
