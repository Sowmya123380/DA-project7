import cv2
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftfreq

# ==========================
# LOAD CASCADES
# ==========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ==========================
# PARAMETERS
# ==========================
FPS = 30
BUFFER_SIZE = 60   # 🔥 reduced for faster response but stable

signal_buffer = []
bpm = None
frequency_hz = 0.0

alpha = 0.92   # 🔥 stronger smoothing (KEY FIX)

# ==========================
# BANDPASS FILTER
# ==========================
def bandpass_filter(signal):
    low = 0.83
    high = 2.0
    nyquist = FPS / 2

    b, a = butter(3, [low / nyquist, high / nyquist], btype='band')
    return filtfilt(b, a, signal)

# ==========================
# BPM CLASSIFICATION
# ==========================
def classify_bpm(bpm):
    if bpm < 50:
        return "LOW"
    elif bpm > 120:
        return "HIGH"
    return "NORMAL"

# ==========================
# CAMERA
# ==========================
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Camera not accessible")
    exit()

# ==========================
# MAIN LOOP
# ==========================
while True:

    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)

        eye_signals = []

        for (ex, ey, ew, eh) in eyes[:2]:

            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

            eye_roi = roi_color[ey:ey+eh, ex:ex+ew]

            if eye_roi.size > 0:
                eye_signals.append(np.mean(eye_roi[:, :, 1]))

        # ==========================
        # SIGNAL COLLECTION
        # ==========================
        if len(eye_signals) > 0:

            signal_buffer.append(np.mean(eye_signals))

            if len(signal_buffer) > BUFFER_SIZE:
                signal_buffer.pop(0)

            # ==========================
            # BPM CALCULATION
            # ==========================
            if len(signal_buffer) == BUFFER_SIZE:

                signal = np.array(signal_buffer)

                # normalize
                signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-6)

                filtered = bandpass_filter(signal)

                fft_vals = np.abs(fft(filtered))
                freqs = fftfreq(len(filtered), d=1/FPS)

                valid = (freqs >= 0.83) & (freqs <= 2.0)

                valid_freqs = freqs[valid]
                valid_fft = fft_vals[valid]

                if len(valid_freqs) > 0:

                    peak_freq = valid_freqs[np.argmax(valid_fft)]
                    raw_bpm = peak_freq * 60
                    frequency_hz = round(peak_freq, 2)

                    # ==========================
                    # 🔥 STRONG STABILITY FIX
                    # ==========================

                    # ignore sudden spikes
                    if bpm is not None and abs(raw_bpm - bpm) > 20:
                        raw_bpm = bpm

                    # smooth output
                    if bpm is None:
                        bpm = raw_bpm
                    else:
                        bpm = alpha * bpm + (1 - alpha) * raw_bpm

                    bpm = int(bpm)

        break

    # ==========================
    # DISPLAY
    # ==========================
    if bpm is not None:

        status = classify_bpm(bpm)

        cv2.putText(frame, f"BPM: {bpm}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Freq: {frequency_hz:.2f} Hz", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.putText(frame, f"Status: {status}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Samples: {len(signal_buffer)}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("AI Heart Rate Monitor (FINAL STABLE)", frame)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()