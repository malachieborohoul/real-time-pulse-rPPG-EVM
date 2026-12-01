import cv2

import mediapipe as mp 

import time as time

import csv

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

SECONDS=20

rows = []
cap = cv2.VideoCapture(0)
start = None
while True:
    ok,frame = cap.read()
    h,w=frame.shape[:2]

    if not ok:
        break

    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=face_mesh.process(rgb)

    status = "lookin for face... "

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        xs = [ln.x*w for ln in landmarks]
        ys = [ln.y*h for ln in landmarks]

        x_max,x_min = max(xs),min(xs)
        y_max,y_min = max(ys),min(ys)

        face_h=y_max-y_min
        face_w=x_max-x_min

        top = max(0,int(y_min))
        left= max(0,int(x_min+face_w*0.3))

        bottom = min(h,int(y_min+face_h*0.3))

        right = min(w,int(x_max-face_w*0.3))

        roi = frame[top:bottom,left:right]

        if roi.size > 0:
            if start is None:
                start = time.time()

            elapsed = time.time()-start
            blue,green,red = cv2.mean(roi)[:3]

            rows.append((elapsed,blue,green,red))

            status = f"recording {elapsed:4.1f} / 20 s "

            cv2.rectangle(frame,(left,top),(right,bottom),(80,200,200),2)

            if elapsed > SECONDS :
                break




    cv2.putText(frame,status,(10,40),cv2.FONT_HERSHEY_SIMPLEX,0.8,(80,200,200),2)

    cv2.imshow("recording",frame)

    if cv2.waitKey(1) & 0xFF==ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

with open("channels.csv","w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["t","blue","green","red"])

    writer.writerows(rows)

print(f"Saved {len(rows)} frames in channels.csv")


        
