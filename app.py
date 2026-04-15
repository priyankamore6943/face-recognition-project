from flask import Flask, render_template, request
import face_recognition
import numpy as np
import cv2
import os
from datetime import datetime

app = Flask(__name__)

# Load known faces
path = 'images'
images = []
classNames = []

for cl in os.listdir(path):
    img = face_recognition.load_image_file(f'{path}/{cl}')
    images.append(img)
    classNames.append(os.path.splitext(cl)[0])

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(img)
        if len(encodings) > 0:
            encodeList.append(encodings[0])
    return encodeList

encodeListKnown = findEncodings(images)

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

    name = "UNKNOWN"

    for encodeFace in encodes:
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        if len(faceDis) > 0:
            matchIndex = np.argmin(faceDis)

            if faceDis[matchIndex] < 0.5:
                name = classNames[matchIndex].upper()
                markAttendance(name)

    return f"Detected: {name}"

if __name__ == '__main__':
    app.run()