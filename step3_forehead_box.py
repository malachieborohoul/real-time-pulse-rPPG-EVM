import cv2

import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)



cap = cv2.VideoCapture(0)

while True:
    ok,frame = cap.read()

    if not ok:
        break
    else:
        h,w = frame.shape[:2]

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            landmarks = result.multi_face_landmarks[0].landmark

            xs = [lm.x*w for  lm in landmarks]
            ys=[lm.y*h for lm in landmarks]

            x_max, x_min = max(xs),min(xs)

            y_max,y_min= max(ys),min(ys)

            face_w=x_max-x_min
            face_h=y_max-y_min

            top = y_min

            left = face_w*0.3+ x_min

            bottom=face_h*0.3+top

            right=x_max-face_w*0.3

            cv2.rectangle(frame,(int(left),int(top)),(int(right),int(bottom)),(80,200,200),2)

        frame = cv2.flip(frame,1)
        cv2.imshow("Camera",frame)

        if cv2.waitKey(1) & 0xFF==ord('q'):
            break

cap.release()

cv2.destroyAllWindows()




        


