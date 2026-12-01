import cv2

import mediapipe as mp


mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

cap = cv2.VideoCapture(0)

frame_count = 0

while True:
    ok,frame = cap.read()

    if not ok:
        break

    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    frame_count +=1

    if frame_count % 30==0:
        if result.multi_face_landmarks:
            points = len(result.multi_face_landmarks[0].landmark)

            print(f"{points}")
        else:
            print("No face")


    frame=cv2.flip(frame,1)
    cv2.imshow("Camera",frame)

    if cv2.waitKey(1) & 0xFF==ord("q"):
        break

cap.release()
cv2.destroyAllWindows()






    