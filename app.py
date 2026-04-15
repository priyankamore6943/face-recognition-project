from flask import Flask, render_template, request
import numpy as np
import cv2
import os
from datetime import datetime

app = Flask(__name__)

# Load known faces


def markAttendance(name):
    with open('Attendance.csv', 'a') as f:
        now = datetime.now()
        dt = now.strftime('%H:%M:%S')
        f.write(f'\n{name},{dt}')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files['image']

    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        return "Face Detected ✅"
    else:
        return "No Face Found ❌"



if __name__ == '__main__':
    app.run()