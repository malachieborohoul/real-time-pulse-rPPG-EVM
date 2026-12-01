"""
Test 3 skin regions on the MC-EVM videos:
  1. "box"      = the old forehead box (top 30% of the face, middle part)
  2. "forehead" = a forehead shape drawn from MediaPipe points (follows the face)
  3. "cheeks"   = both cheeks, drawn from MediaPipe points

For each region it computes the pulse with GREEN and with POS, and compares
with the smartwatch. It also saves one picture per video with the 3 regions
drawn on it (folder: region_pictures), so you can check they sit on skin.

How to use: change VIDEO_FOLDER below, then run:
    python test_regions_mcevm.py
"""
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

VIDEO_FOLDER = "/Users/Zhuanz2/Documents/PROJECTS/opencv/archive"   # <-- change this

# ---------- settings ----------
LOW_HZ, HIGH_HZ = 0.7, 4.0      # 42 to 240 bpm
FILTER_ORDER = 3
MAX_BPM = 150
PROMINENCE_FACTOR = 0.3
SKIP_START_SECONDS = 0.5        # the camera is still adjusting at the very start
POS_WINDOW_SECONDS = 1.6        # window length used by the POS method
SECONDS_PER_MINUTE = 60

# MediaPipe Face Mesh point numbers that outline each region
FOREHEAD = [109, 10, 338, 337, 336, 9, 107, 108]
LEFT_CHEEK = [117, 118, 101, 36, 205, 187, 123]
RIGHT_CHEEK = [346, 347, 330, 266, 425, 411, 352]

# smartwatch pulse for each video (from mc-evm_results.xlsx)
WATCH = {"1.mp4": 81, "2.mp4": 93, "3.mp4": 52, "4.mp4": 65, "5.mp4": 84, "6.mp4": 86,
         "7.mp4": 91, "8.mp4": 123, "9.mp4": 105, "10.mp4": 73, "11.mp4": 100}


def mean_colour(frame, polygons):
    """Mean blue, green, red inside one or more polygons."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for poly in polygons:
        cv2.fillPoly(mask, [poly], 255)
    if mask.sum() == 0:
        return None
    b, g, r = cv2.mean(frame, mask=mask)[:3]
    return r, g, b


def points(landmarks, ids, w, h):
    return np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in ids], dtype=np.int32)


def bandpass(x, fs):
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x - x.mean())


def pos_signal(rgb, fs):
    """POS method: mixes red, green, blue so that changes shared by all colours cancel."""
    n = rgb.shape[1]
    win = int(POS_WINDOW_SECONDS * fs)
    out = np.zeros(n)
    project = np.array([[0, 1, -1], [-2, 1, 1]])
    for end in range(win, n + 1):
        chunk = rgb[:, end - win:end]
        chunk = chunk / chunk.mean(axis=1, keepdims=True)    # divide each colour by its average
        s = project @ chunk
        h = s[0] + (s[0].std() / (s[1].std() + 1e-12)) * s[1]
        out[end - win:end] += h - h.mean()
    return out


def pulse(t, signal, fs):
    """Same peak method as the app, pulse from the mean gap."""
    filtered = bandpass(signal, fs)
    peaks, _ = find_peaks(filtered, distance=max(1, int(fs * SECONDS_PER_MINUTE / MAX_BPM)),
                          prominence=PROMINENCE_FACTOR * filtered.std())
    if len(peaks) < 3:
        return None
    return SECONDS_PER_MINUTE / np.mean(np.diff(t[peaks]))


folder = Path(VIDEO_FOLDER)
picture_folder = Path(__file__).with_name("region_pictures")
picture_folder.mkdir(exist_ok=True)
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
results = []

for name in sorted(WATCH, key=lambda n: int(n.split(".")[0])):
    found = list(folder.rglob(name))
    if not found:
        print(f"{name}: not found")
        continue
    cap = cv2.VideoCapture(str(found[0]))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    times, colours = [], {"box": [], "forehead": [], "cheeks": []}
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = frame_number / fps
        frame_number += 1
        if now < SKIP_START_SECONDS:
            continue
        h, w = frame.shape[:2]
        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            continue
        lm = result.multi_face_landmarks[0].landmark

        # region 1: the old box
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        fw, fh = x1 - x0, y1 - y0
        box = np.array([[x0 + 0.32 * fw, y0], [x1 - 0.32 * fw, y0],
                        [x1 - 0.32 * fw, y0 + 0.30 * fh], [x0 + 0.32 * fw, y0 + 0.30 * fh]], dtype=np.int32)
        # regions 2 and 3: shapes that follow the face points
        forehead = points(lm, FOREHEAD, w, h)
        cheeks = [points(lm, LEFT_CHEEK, w, h), points(lm, RIGHT_CHEEK, w, h)]

        values = {"box": mean_colour(frame, [box]),
                  "forehead": mean_colour(frame, [forehead]),
                  "cheeks": mean_colour(frame, cheeks)}
        if any(v is None for v in values.values()):
            continue
        times.append(now)
        for key in colours:
            colours[key].append(values[key])

        if frame_number == n_frames // 2:                     # save one picture to check the regions
            pic = frame.copy()
            cv2.polylines(pic, [box], True, (0, 200, 255), 2)        # orange = old box
            cv2.polylines(pic, [forehead], True, (0, 255, 0), 2)     # green = forehead shape
            cv2.polylines(pic, cheeks, True, (255, 0, 255), 2)       # pink = cheeks
            cv2.imwrite(str(picture_folder / name.replace(".mp4", ".png")), pic)
    cap.release()

    t = np.array(times)
    grid = np.arange(t[0], t[-1], 1 / fps)                    # even time steps (fills missed frames)
    row = {"video": name, "watch": WATCH[name]}
    for key, vals in colours.items():
        rgb = np.array(vals).T                                # 3 rows: red, green, blue
        rgb = np.vstack([np.interp(grid, t, c) for c in rgb])
        green = pulse(grid, rgb[1], fps)
        pos = pulse(grid, pos_signal(rgb, fps), fps)
        row[f"{key}_green"] = None if green is None else round(green, 1)
        row[f"{key}_pos"] = None if pos is None else round(pos, 1)
    results.append(row)
    print(row)

# average error of each column
print("\nAverage error against the watch (bpm):")
for col in [c for c in results[0] if c not in ("video", "watch")]:
    errors = [abs(r[col] - r["watch"]) for r in results if r[col] is not None]
    close = sum(e <= 5 for e in errors)
    print(f"  {col:16s} {np.mean(errors):5.1f}   within 5 bpm: {close}/{len(results)}")

out = Path(__file__).with_name("regions_comparison.csv")
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)
print(f"\nsaved {out} and pictures in {picture_folder}")
