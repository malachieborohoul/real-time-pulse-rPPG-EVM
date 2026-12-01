import cv2

cap = cv2.VideoCapture()

while True:
    ok,frame=cap.read()

    if not ok:
        break

    cv2.imshow("Camera", frame) 

    if cv2.waitKey(1) & 0xFF==ord("q"):
        break

cap.release()
cv2.destroyAllWindows()