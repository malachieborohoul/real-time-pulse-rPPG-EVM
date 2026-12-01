import time 
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter,filtfilt, find_peaks

MIN_BPM = 42    # slowest heart rate we expect
MAX_BPM = 180   # fastest heart rate we expect

LOW_HZ = MIN_BPM / 60      # 0.7 Hz, filter lower edge
HIGH_HZ = MAX_BPM / 60     # 3.0 Hz, filter upper edge
MIN_GAP_SECONDS = 60 / MAX_BPM   # 0.33 s, shortest time between two beats


def analyze(times,greens):
    t = np.array(times)
    green = np.array(greens)

    duration = t[-1] - t[0]
    if duration < 5:
        return None
    fs = (len(t)-1)/duration
    signal = green-green.mean()
    b,a=butter(3,[LOW_HZ,HIGH_HZ],btype="band",fs=fs)

    filtered=filtfilt(b,a,signal)
    min_gap= max(1,int(fs*MIN_GAP_SECONDS))

    peaks,_=find_peaks(filtered,distance=min_gap,prominence=0.3*filtered.std())
    bpm = None
    if len(peaks) >=3:
        bpm = 60/ np.median(np.diff(t[peaks]))


WINDOW_SECONDS=10;


cap = cv2.VideoCapture(0);

face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)

times = deque()

greens = deque()
last_calc=time.time()
bpm=None


while True:
    ok,frame = cap.read(cap)
    if not ok:
        break

    h,w= frame.shape[:2]
    now=time.time()

    result=face_mesh.process(cv2.colorChange(frame,cv2.COLOR_BGR2RGB))


    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark
        xs = [lm.x*w for lm in landmarks]
        ys = [lm.y*h for lm in landmarks]

        x_min, x_max = min(xs),max(xs)
        y_min,y_max=min(ys), max(ys)

        face_w = x_max - x_min
        face_h = y_max - y_min

        top = max(0,int(y_min))
        bottom = min(h,int(y_min+face_h*0.3))
        left=max(0,int(face_w*0.32+x_min))
        right=min(w,int(x_max-face_w*0.32))

        roi= frame[top:bottom,left:right]


        if roi.size > 0:
            if times and now - times[-1] > 1:
                times.clear()
                greens.clear()

            times.append(now)
            greens.append(cv2.mean(roi)[1])
            cv2.rectangle(frame,(left,top),(right,bottom),(80,200,200),2)

        while times and now - times[0] > WINDOW_SECONDS:
            times.popleft()
            greens.popleft()


        face_is_fresh = len(times) > 0 and now-times[-1] < 1
        filtered,peaks=[],[]

        if face_is_fresh:
            analysis = analyze(times,greens)
            if analysis is not None:
                new_bpm,filtered,peaks=analysis
            else:
                new_bpm=None
            if now - last_calc >=1:
                last_calc=now
                bpm=new_bpm








