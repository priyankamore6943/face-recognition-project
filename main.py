import cv2
import face_recognition
import os
import csv
import numpy as np
from datetime import datetime

path = 'images'
images = []
classNames = []

# Load images
for cl in os.listdir(path):
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)

    name = cl.split('.')[0]
    classNames.append(name.upper())   # ✅ FIX (inside loop)

# Student Data
student_data = {
    "PIYA": {"roll": "101", "mobile": "9876543210"},
    "NISHI": {"roll": "102", "mobile": "9123456780"},
    "SANJYOT": {"roll": "103", "mobile": "9988776655"}
}

# Encode faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if len(encodes) > 0:
            encodeList.append(encodes[0])
    return encodeList

encodeListKnown = findEncodings(images)
print("Encoding Complete ✅")

# Attendance function
def markAttendance(name):
    if name not in student_data:
        print("Unknown face detected ❌")
        return

    now = datetime.now()
    dtString = now.strftime('%H:%M:%S')
    dateString = now.strftime('%Y-%m-%d')

    roll = student_data[name]["roll"]
    mobile = student_data[name]["mobile"]

    with open('Attendance.csv', 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, roll, mobile, dateString, dtString])

# Start camera
cap = cv2.VideoCapture(0)

marked_names = set()

while True:
    success, img = cap.read()
    if not success:
        break

    imgS = cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        if len(faceDis) > 0:
            matchIndex = np.argmin(faceDis)

            if faceDis[matchIndex] < 0.5:
                name = classNames[matchIndex]
            else:
                name = "UNKNOWN"
        else:
            name = "UNKNOWN"

        # Draw box
        y1,x2,y2,x1 = faceLoc
        y1,x2,y2,x1 = y1*4,x2*4,y2*4,x1*4

        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(img,name,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

        # ✅ AUTO EXIT AFTER SUCCESS
        if name != "UNKNOWN" and name not in marked_names:
            markAttendance(name)
            marked_names.add(name)

            print(f"{name} marked, closing camera...")

            cv2.imshow('Attendance System', img)
            cv2.waitKey(2000)  # 2 sec show

            cap.release()
            cv2.destroyAllWindows()
            exit()

    cv2.imshow('Attendance System', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()