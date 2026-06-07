from flask import Flask, render_template, Response
import cv2
from rppg_core import chrom_rppg
import pandas as pd
import time

app = Flask(__name__)
cam = cv2.VideoCapture(0)

bpm_global = 0

log = []

def generate():

    global bpm_global, log

    while True:

        success, frame = cam.read()
        if not success:
            break

        frame, bpm = chrom_rppg(frame)

        if bpm:
            bpm_global = bpm
            log.append([time.time(), bpm])

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/bpm')
def bpm():
    return {"bpm": bpm_global}

@app.route('/save')
def save():
    df = pd.DataFrame(log, columns=["time", "bpm"])
    df.to_csv("bpm_log.csv", index=False)
    return "Saved"

if __name__ == "__main__":
    app.run(debug=True)