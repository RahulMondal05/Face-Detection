import cv2  # import OpenCV
import os

# Get the path to Haarcascade file from OpenCV's built-in folder
alg = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# Load the cascade
cascade = cv2.CascadeClassifier(alg)

# Check if the file is loaded successfully
if cascade.empty():
    raise IOError("Unable to load the face cascade classifier XML file.")

# Initialize camera
cam = cv2.VideoCapture(0)

while True:
    ret, img = cam.read()
    if not ret:
        print("Failed to grab frame")
        break

    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

    faces = cascade.detectMultiScale(grayImg, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("FaceDetect", img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # press 'q' to quit
        break

cam.release()
cv2.destroyAllWindows()
