import time
from collections import deque
import cv2
import mediapipe as mp

WINDOW_SECONDS = 10

cap = cv2.VideoCapture(0)

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(max_num_faces = 1)

times = deque()

greens = deque()

last_print=time.time()

start = None




while True:

    ok, frame = cap.read()

    if not ok:
        break

    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    h,w=frame.shape[:2]

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        xs=[ln.x*w for ln in landmarks]
        ys=[ln.y*h for ln in landmarks]

        x_max,x_min= max(xs),min(xs)

        y_max,y_min = max(ys),min(ys)


        face_h = y_max-y_min

        face_w = x_max-x_min


        top = max(0,int(y_min))
        left = max(0,int(face_w*0.32+x_min))

        bottom=min(h,int(face_h*0.3+y_min))

        right = min(w, int(x_max-face_w*.32))

        roi = frame[top:bottom,left:right]

        if roi.size > 0:
            if start is None:
                start = time.time()
            now=time.time()
            times.append(now)
            greens.append(cv2.mean(roi)[1])
            elapsed = time.time()-start

            while times and times[0] < now-WINDOW_SECONDS:
                times.popleft()
                greens.popleft()

            cv2.rectangle(frame,(int(left),int(top)), (int(right),int(bottom)),(80,200,200),2)


    if time.time() - last_print >=1:
        print(f"values kept in the buffer {len(greens)}")
        last_print = time.time()

    cv2.putText(frame,f"time {elapsed:.1f} buffer {len(greens)} values",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)

    cv2.imshow("live buffer",frame)

    if cv2.waitKey(1) & 0xFF==ord("q"):
        break

cap.release()

cv2.destroyAllWindows()









