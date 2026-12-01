import cv2
import mediapipe as mp

import numpy as np



cap = cv2.VideoCapture(0)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

frame_count=0

while True:
    ok,frame = cap.read()

    h,w=frame.shape[:2]

    if not ok:
        break

    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    results=face_mesh.process(rgb)

    if results.multi_face_landmarks:
       landmarks= results.multi_face_landmarks[0].landmark
       xs =[lm.x*w for lm in landmarks]
       ys = [lm.y*h for lm in landmarks]

       x_max,x_min = max(xs),min(xs)
       y_max,y_min= max(ys),min(ys)

       face_h = y_max-y_min
       face_w = x_max-x_min

       top = max(0,int(y_min))
       left=max(0,int(face_w*0.3 + x_min))
       bottom = min(h,int(top+ face_h*0.3 ))
       right = min(w,int(x_max - face_w*0.3))

       roi = frame[top:bottom, left:right]

       if roi.size > 0:
           green_mean = float(np.mean(roi[:,:,1]))
           frame_count +=1

           if frame_count % 30==0:
               print(f"frame {frame_count} : green mean {green_mean}")
            
       cv2.imshow("Forehead", roi)


       cv2.rectangle(frame,(int(left),int(top)),(int(right),int(bottom)),(80,200,200),2)
    cv2.imshow("Camera",frame)


    if cv2.waitKey(1) & 0xFF==ord("q"):
        break

cap.release()
cv2.destroyAllWindows()



