import numpy as np
import cv2

#uses the pre-built functions for identifiying different parts of the body
detectors = [
    ("Face",       cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'), (0, 255, 0)),
    ("Eyes",       cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml'),                 (255, 0, 0)),
    ("Upper Body", cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml'),           (0, 165, 255)),
    ("Full Body",  cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml'),            (255, 0, 255)),
]
#uses the computer webcam
cap = cv2.VideoCapture(0)
#while it's running it would show a rectangle square showing the video if there is an error it would close and send message
while True:
    ret, frame = cap.read()
    if not ret:
        print("error")
        break

#color of the box
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

#size of the different boxes for the identifying the person
    for label, cascade, color in detectors:
        objects = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=3, minSize=(30, 30))
        for (x, y, w, h) in objects:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("frame", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()