import cv2
import numpy as np
from sklearn.ensemble import RandomForestRegressor

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

model = RandomForestRegressor()
model.fit([[0,0,0,0,0],[1,1,1,1,1],[2,2,2,2,2]],[60,75,95])

signal_buffer = []
bpm = 75
freq = 1.25

def process_frame(frame):

    global bpm, freq, signal_buffer

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:

        roi = frame[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)

        signals = []

        for (ex,ey,ew,eh) in eyes[:2]:
            eye_roi = roi[ey:ey+eh, ex:ex+ew]
            if eye_roi.size > 0:
                signals.append(np.mean(eye_roi[:,:,1]))

        if signals:

            signal_buffer.append(np.mean(signals))

            if len(signal_buffer) > 60:
                signal_buffer.pop(0)

            features = [
                np.mean(signal_buffer),
                np.std(signal_buffer),
                np.max(signal_buffer)-np.min(signal_buffer),
                np.median(signal_buffer),
                np.mean(np.diff(signal_buffer)**2)
            ]

            X = np.array(features).reshape(1,-1)
            bpm = int(model.predict(X)[0])
            bpm = max(50,min(120,bpm))
            freq = round(bpm/60,2)

        break

    return frame, bpm, freq