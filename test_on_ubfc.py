"""
Test my rPPG code on UBFC-rPPG (good videos + finger sensor as the true pulse).

For every 10 seconds of video it compares:
  - "app"      : my live app's method (forehead box, green, peaks, median gap)
  - "app_fft"  : forehead box, green, strongest rhythm instead of peaks
  - "pos"      : forehead + cheeks, POS colour mix, peaks
  - "pos_fft"  : forehead + cheeks, POS colour mix, strongest rhythm
with the pulse of the FINGER SENSOR in the same 10 seconds.

It also saves each video's colour signals (folder: ubfc_signals), so they can
be analysed again later without re-reading the videos.

How to use:
1. Change DATA_FOLDER below to your UBFC-rPPG folder (works for DATASET_1 and DATASET_2).
2. Start with MAX_VIDEOS = 3 to check it works, then set MAX_VIDEOS = None for all videos.
3. Run:  python test_on_ubfc.py
"""
import csv
import re
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

DATA_FOLDER = r"D:\UBFC rPPG\DATASET_1\DATASET_1"   # <-- change this
MAX_VIDEOS = 1                                      # None = all videos

# ---------- settings (same as the live app) ----------
WINDOW_SECONDS = 10
STEP_SECONDS = 5               # a new 10-second window every 5 seconds
LOW_HZ, HIGH_HZ = 0.7, 4.0     # 42 to 240 bpm (the wide human range)
FILTER_ORDER = 3
MAX_BPM = 150
PROMINENCE_FACTOR = 0.3
POS_WINDOW_SECONDS = 1.6
SECONDS_PER_MINUTE = 60
FOREHEAD_HEIGHT, FOREHEAD_SIDE_CUT = 0.30, 0.32

# MediaPipe point numbers for the skin regions
FOREHEAD = [109, 10, 338, 337, 336, 9, 107, 108]
LEFT_CHEEK = [117, 118, 101, 36, 205, 187, 123]
RIGHT_CHEEK = [346, 347, 330, 266, 425, 411, 352]


# ---------------- reading the data ----------------
def find_ground_truth(folder):
    """DATASET_2 uses ground_truth.txt, DATASET_1 uses gtdump.xmp."""
    for name in ("ground_truth.txt", "gtdump.xmp"):
        if (folder / name).exists():
            return folder / name
    return None


def read_ground_truth(path):
    """Return time (s) and the finger PPG wave, for both UBFC-rPPG formats."""
    if path.name == "gtdump.xmp":
        # DATASET_1: columns = time (ms), heart rate, SpO2, PPG wave
        data = np.loadtxt(path, delimiter=",")
        return data[:, 0] / 1000.0, data[:, 3]
    # DATASET_2: line 1 = PPG wave, line 2 = heart rate, line 3 = time (s)
    rows = [line.split() for line in open(path) if line.strip()]
    return np.array(rows[2], dtype=float), np.array(rows[0], dtype=float)


def mean_colour(frame, polygons):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for poly in polygons:
        cv2.fillPoly(mask, [poly], 255)
    if mask.sum() == 0:
        return None
    b, g, r = cv2.mean(frame, mask=mask)[:3]
    return r, g, b


def points(lm, ids, w, h):
    return np.array([[int(lm[i].x * w), int(lm[i].y * h)] for i in ids], dtype=np.int32)


def read_video(path, face_mesh):
    """Return fps, frame times, and the mean colour of the box and of the skin regions."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    times, box_rgb, skin_rgb = [], [], []
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = frame_number / fps                       # time from the video, not the clock
        frame_number += 1
        if frame_number % 300 == 0:
            print(f"    frame {frame_number}")
        h, w = frame.shape[:2]
        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            continue
        lm = result.multi_face_landmarks[0].landmark
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        fw, fh = x1 - x0, y1 - y0
        box = np.array([[x0 + FOREHEAD_SIDE_CUT * fw, y0], [x1 - FOREHEAD_SIDE_CUT * fw, y0],
                        [x1 - FOREHEAD_SIDE_CUT * fw, y0 + FOREHEAD_HEIGHT * fh],
                        [x0 + FOREHEAD_SIDE_CUT * fw, y0 + FOREHEAD_HEIGHT * fh]], dtype=np.int32)
        skin = [points(lm, FOREHEAD, w, h), points(lm, LEFT_CHEEK, w, h), points(lm, RIGHT_CHEEK, w, h)]
        a, b = mean_colour(frame, [box]), mean_colour(frame, skin)
        if a is None or b is None:
            continue
        times.append(now)
        box_rgb.append(a)
        skin_rgb.append(b)
    cap.release()
    return fps, np.array(times), np.array(box_rgb).T, np.array(skin_rgb).T


# ---------------- the methods ----------------
def bandpass(x, fs):
    sos = butter(FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x - x.mean())


def pos_signal(rgb, fs):
    n = rgb.shape[1]
    win = int(POS_WINDOW_SECONDS * fs)
    out = np.zeros(n)
    project = np.array([[0, 1, -1], [-2, 1, 1]])
    for end in range(win, n + 1):
        chunk = rgb[:, end - win:end]
        chunk = chunk / chunk.mean(axis=1, keepdims=True)
        s = project @ chunk
        h = s[0] + (s[0].std() / (s[1].std() + 1e-12)) * s[1]
        out[end - win:end] += h - h.mean()
    return out


def pulse_by_peaks(t, x, fs):
    """Like the live app: filter, find peaks, 60 / median gap."""
    f = bandpass(x, fs)
    peaks, _ = find_peaks(f, distance=max(1, int(fs * SECONDS_PER_MINUTE / MAX_BPM)),
                          prominence=PROMINENCE_FACTOR * f.std())
    if len(peaks) < 3:
        return None
    return SECONDS_PER_MINUTE / np.median(np.diff(t[peaks]))


def pulse_by_rhythm(x, fs):
    """Strongest rhythm between 42 and 240 bpm."""
    f = bandpass(x, fs)
    n = 16 * len(f)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    power = np.abs(np.fft.rfft(f * np.hanning(len(f)), n))
    inside = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    return SECONDS_PER_MINUTE * freqs[inside][power[inside].argmax()]


# ---------------- main loop ----------------
def subject_number(path):
    found = re.findall(r"\d+", path.parent.name)
    return int(found[-1]) if found else 0


folder = Path(DATA_FOLDER)
videos = sorted(folder.rglob("*.avi"), key=subject_number)
videos = [v for v in videos if find_ground_truth(v.parent) is not None]   # only videos with a finger sensor file
if MAX_VIDEOS:
    videos = videos[:MAX_VIDEOS]
print(f"found {len(videos)} videos")

signal_folder = Path(__file__).with_name("ubfc_signals")
signal_folder.mkdir(exist_ok=True)
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
methods = ["app", "app_fft", "pos", "pos_fft"]
all_rows = []

for video in videos:
    name = video.parent.name
    gt_file = find_ground_truth(video.parent)
    print(f"{name}: reading video...")
    fps, t, box_rgb, skin_rgb = read_video(video, face_mesh)
    gt_time, gt_ppg = read_ground_truth(gt_file)

    # save the signals so they can be analysed again later
    with open(signal_folder / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "box_r", "box_g", "box_b", "skin_r", "skin_g", "skin_b"])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.4f}"] + [f"{v:.4f}" for v in box_rgb[:, i]] + [f"{v:.4f}" for v in skin_rgb[:, i]])
    with open(signal_folder / f"{name}_finger.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "ppg"])
        for ti, pi in zip(gt_time, gt_ppg):
            w.writerow([f"{ti:.4f}", f"{pi:.6f}"])

    # even time steps for the camera signals and the finger signal
    grid = np.arange(t[0], t[-1], 1 / fps)
    box = np.vstack([np.interp(grid, t, c) for c in box_rgb])
    skin = np.vstack([np.interp(grid, t, c) for c in skin_rgb])
    finger = np.interp(grid, gt_time, gt_ppg)

    start = grid[0]
    while start + WINDOW_SECONDS <= grid[-1]:
        inside = (grid >= start) & (grid < start + WINDOW_SECONDS)
        tw = grid[inside]
        row = {"video": name, "start_s": round(start, 1),
               "finger": round(pulse_by_rhythm(finger[inside], fps), 1)}
        app = pulse_by_peaks(tw, box[1, inside], fps)
        pos = pos_signal(skin[:, inside], fps)
        pos_peaks = pulse_by_peaks(tw, pos, fps)
        row["app"] = None if app is None else round(app, 1)
        row["app_fft"] = round(pulse_by_rhythm(box[1, inside], fps), 1)
        row["pos"] = None if pos_peaks is None else round(pos_peaks, 1)
        row["pos_fft"] = round(pulse_by_rhythm(pos, fps), 1)
        all_rows.append(row)
        start += STEP_SECONDS

    mine = [r for r in all_rows if r["video"] == name]
    summary = "  ".join(
        f"{m}: {np.mean([abs(r[m] - r['finger']) for r in mine if r[m] is not None]):5.1f}" for m in methods)
    print(f"{name}: {len(mine)} windows, finger pulse about {np.median([r['finger'] for r in mine]):.0f} bpm | "
          f"average error  {summary}")

# ---------------- overall summary ----------------
print("\nOVERALL (every 10-second window of every video), error against the finger sensor:")
for m in methods:
    errors = np.array([abs(r[m] - r["finger"]) for r in all_rows if r[m] is not None])
    print(f"  {m:8s} average error {errors.mean():5.1f} bpm   within 5 bpm: {100 * (errors <= 5).mean():3.0f}% of windows")

out = Path(__file__).with_name("ubfc_results.csv")
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["video", "start_s", "finger"] + methods)
    writer.writeheader()
    writer.writerows(all_rows)
print(f"\nsaved {out} and the signals in {signal_folder}")