import cv2
import numpy as np

# face detection using Haar cascade provided by OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def detect_and_anonymize(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        # blur the face region for privacy
        face_region = image[y:y+h, x:x+w]
        blurred = cv2.GaussianBlur(face_region, (99, 99), 30)
        image[y:y+h, x:x+w] = blurred
    return image, faces


def extract_face(image, box, size=(96,96)):
    x, y, w, h = box
    face = image[y:y+h, x:x+w]
    face = cv2.resize(face, size)
    face = face.astype('float32') / 255.0
    return face
