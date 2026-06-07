import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

buffer_r, buffer_g, buffer_b = [], [], []

def chrom_rppg(frame):

    global buffer_r, buffer_g, buffer_b

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    bpm = None

    for (x,y,w,h) in faces:

        roi = frame[y:y+h, x:x+w]

        r = np.mean(roi[:,:,2])
        g = np.mean(roi[:,:,1])
        b = np.mean(roi[:,:,0])

        buffer_r.append(r)
        buffer_g.append(g)
        buffer_b.append(b)

        if len(buffer_r) > 60:
            buffer_r.pop(0)
            buffer_g.pop(0)
            buffer_b.pop(0)

        if len(buffer_r) == 60:

            r = np.array(buffer_r)
            g = np.array(buffer_g)
            b = np.array(buffer_b)

            # CHROM method (real rPPG)
            X = 3*r - 2*g
            Y = 1.5*r + g - 1.5*b

            signal = X - np.mean(X) - (Y - np.mean(Y))

            fft = np.abs(np.fft.rfft(signal))
            freqs = np.fft.rfftfreq(len(signal), d=1/30)

            idx = np.argmax(fft)

            bpm = int(freqs[idx] * 60)

    return frame, bpm