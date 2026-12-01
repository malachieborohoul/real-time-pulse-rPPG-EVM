"""
Run my pulse algorithm on the MC-EVM Kaggle videos and compare with the
smartwatch ("correct pulse") and with MC-EVM's own result.

How to use:
1. Put this file anywhere.
2. Change VIDEO_FOLDER below to the folder where the videos (1.mp4 ... 11.mp4) are.
3. Run:  python test_on_mcevm_videos.py
4. It prints a table and saves it as mcevm_comparison.csv next to this script,
   plus each video's raw red/green/blue signal in the folder mcevm_signals.

The only real difference from the live app: the time of each frame comes from
the VIDEO (frame number / fps), not from the clock.
"""
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

VIDEO_FOLDER = "/Users/Zhuanz2/Documents/PROJECTS/opencv/archive"   # <-- change this


# ---------- same settings as the live app ----------
MIN_BPM = 42
MAX_BPM = 150
LOW_HZ = 0.7
HIGH_HZ = 4.0
FILTER_ORDER = 3
PROMINENCE_FACTOR = 0.3
MIN_BEATS = 3
SECONDS_PER_MINUTE = 60
FOREHEAD_HEIGHT = 0.30
FOREHEAD_SIDE_CUT = 0.32

# ---------- answer key, copied from mc-evm_results.xlsx ----------
# video name: (smartwatch pulse, MC-EVM pulse)
ANSWER_KEY = {
    "1.mp4": (81, 79.44),   "2.mp4": (93, 91.88),   "3.mp4": (52, 54.12),
    "4.mp4": (65, 62.33),   "5.mp4": (84, 83.83),   "6.mp4": (86, 84.33),
    "7.mp4": (91, 87.31),   "8.mp4": (123, 124.39), "9.mp4": (105, 107.71),
    "10.mp4": (73, 70.93),  "11.mp4": (100, 98.81),
}


# MC-EVM's own frequency band for each video (Hz), from the "Notes" column
MCEVM_BAND = {
    "1.mp4": (1.15, 1.45), "2.mp4": (1.5, 1.75),  "3.mp4": (0.75, 0.95),
    "4.mp4": (0.99, 1.15), "5.mp4": (1.37, 1.45), "6.mp4": (1.41, 1.45),
    "7.mp4": (1.44, 1.54), "8.mp4": (2.0, 2.15),  "9.mp4": (1.72, 1.8),
    "10.mp4": (1.14, 1.25), "11.mp4": (1.61, 1.7),
}


def strongest_rhythm(t, values, low=LOW_HZ, high=HIGH_HZ):
    """Pulse = the strongest rhythm between low and high Hz (no peak counting)."""
    t = np.array(t)
    x = np.array(values)
    fs = (len(t) - 1) / (t[-1] - t[0])
    grid = np.arange(t[0], t[-1], 1 / fs)                # even time steps
    x = np.interp(grid, t, x - x.mean())
    n = 16 * len(x)                                      # fine frequency steps
    freqs = np.fft.rfftfreq(n, 1 / fs)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    inside = (freqs >= low) & (freqs <= high)
    return SECONDS_PER_MINUTE * freqs[inside][power[inside].argmax()]


def three_pulses(t, values, low=LOW_HZ, high=HIGH_HZ):
    """Filter + find beats, then return pulse by median gap, mean gap and counting."""
    t = np.array(t)
    x = np.array(values)
    duration = t[-1] - t[0]
    fs = (len(t) - 1) / duration
    signal = x - x.mean()                                  # remove the DC component
    sos = butter(FILTER_ORDER, [low, high], btype="band", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, signal)
    min_gap = max(1, int(fs * SECONDS_PER_MINUTE / MAX_BPM))
    peaks, _ = find_peaks(filtered, distance=min_gap,
                          prominence=PROMINENCE_FACTOR * filtered.std())
    if len(peaks) < MIN_BEATS:
        return None, None, None, len(peaks)
    gaps = np.diff(t[peaks])
    by_median = SECONDS_PER_MINUTE / np.median(gaps)
    by_mean = SECONDS_PER_MINUTE / np.mean(gaps)
    by_count = len(peaks) * SECONDS_PER_MINUTE / duration
    return by_median, by_mean, by_count, len(peaks)


def read_video(path, face_mesh):
    """Return the time of each frame and the forehead's mean red and green."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    times, reds, greens, blues = [], [], [], []
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = frame_number / fps                     # time from the video, not the clock
        frame_number += 1

        h, w = frame.shape[:2]
        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            continue
        landmarks = result.multi_face_landmarks[0].landmark
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
        face_w, face_h = x_max - x_min, y_max - y_min

        top = max(0, int(y_min))
        bottom = min(h, int(y_min + FOREHEAD_HEIGHT * face_h))
        left = max(0, int(x_min + FOREHEAD_SIDE_CUT * face_w))
        right = min(w, int(x_max - FOREHEAD_SIDE_CUT * face_w))
        roi = frame[top:bottom, left:right]
        if roi.size == 0:
            continue
        blue_mean, green_mean, red_mean = cv2.mean(roi)[:3]   # OpenCV order: B, G, R
        times.append(now)
        greens.append(green_mean)
        reds.append(red_mean)
        blues.append(blue_mean)
    cap.release()
    return fps, frame_number, times, reds, greens, blues


def fmt(v):
    return "-" if v is None else f"{v:.1f}"


folder = Path(VIDEO_FOLDER)
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
rows = []
signal_folder = Path(__file__).with_name("mcevm_signals")    # raw signals, for checking later
signal_folder.mkdir(exist_ok=True)

for name in sorted(ANSWER_KEY, key=lambda n: int(n.split(".")[0])):
    found = list(folder.rglob(name))
    if not found:
        print(f"{name}: not found in {folder}")
        continue
    watch, evm = ANSWER_KEY[name]
    fps, n_frames, times, reds, greens, blues = read_video(found[0], face_mesh)
    with open(signal_folder / name.replace(".mp4", ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "red", "green", "blue"])
        for row_values in zip(times, reds, greens, blues):
            w.writerow([f"{v:.4f}" for v in row_values])
    if len(times) < 2 or times[-1] - times[0] < 5:
        print(f"{name}: face found in too few frames")
        continue
    g = three_pulses(times, greens)
    r = three_pulses(times, reds)
    low, high = MCEVM_BAND[name]
    g_narrow = three_pulses(times, greens, low, high)       # same code, MC-EVM's narrow band
    g_fft = strongest_rhythm(times, greens)
    row = {
        "video": name, "fps": round(fps, 1), "seconds": round(n_frames / fps, 1),
        "face_frames_%": round(100 * len(times) / n_frames),
        "watch": watch, "mc_evm": evm,
        "green_median": fmt(g[0]), "green_mean": fmt(g[1]), "green_count": fmt(g[2]),
        "red_median": fmt(r[0]), "red_mean": fmt(r[1]), "red_count": fmt(r[2]),
        "green_strongest_rhythm": fmt(g_fft),
        "green_with_mcevm_band": fmt(g_narrow[1]),
    }
    rows.append(row)
    print(f"{name:7s} watch {watch:5.1f} | MC-EVM {evm:6.2f} | "
          f"green: median {fmt(g[0]):>6} mean {fmt(g[1]):>6} count {fmt(g[2]):>6} | "
          f"red: median {fmt(r[0]):>6} mean {fmt(r[1]):>6} count {fmt(r[2]):>6} | "
          f"strongest rhythm {fmt(g_fft):>6} | with MC-EVM band {fmt(g_narrow[1]):>6} | "
          f"{fps:.0f} fps, {row['seconds']} s, face in {row['face_frames_%']}% of frames")

if rows:
    out = Path(__file__).with_name("mcevm_comparison.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {out}")
