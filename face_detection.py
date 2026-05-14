
import cv2
 
# ── 1. Load the cascade classifier ──────────────────────────
# Download from: https://github.com/Itseez/opencv/tree/master/data/haarcascades
# Place the .xml file inside a folder called 'Cascades/'
faceCascade = cv2.CascadeClassifier('Cascades/haarcascade_frontalface_default.xml')
 
# ── 2. Read images from the Photos/ folder ───────────────────
img1 = cv2.imread('Photos\1.jpg')
img2 = cv2.imread('Photos\2.jpeg')
img3 = cv2.imread('Photos\3.jpeg')
 
# ── 3. Convert each image to grayscale ───────────────────────
imgGray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
imgGray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
imgGray3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)
imgGray4 = cv2.cvtColor(img4, cv2.COLOR_BGR2GRAY)
 
# ── 4. Detect faces in each grayscale image ──────────────────
# detectMultiScale(image, scaleFactor, minNeighbors)
#   scaleFactor  — zoom between two successive scans (1.1 = 10% steps)
#   minNeighbors — how many overlapping detections needed to confirm a face
#                  higher value = fewer false positives but may miss faces
face1 = faceCascade.detectMultiScale(imgGray1, 1.1, 4)
face2 = faceCascade.detectMultiScale(imgGray2, 1.2, 4)
face3 = faceCascade.detectMultiScale(imgGray3, 1.3, 6)
face4 = faceCascade.detectMultiScale(imgGray4, 1.1, 8)
 
# ── 5. Draw rectangles around detected faces ─────────────────
# cv2.rectangle(image, top-left corner, bottom-right corner, color BGR, thickness)
for (x, y, w, h) in face1:
    cv2.rectangle(img1, (x, y), (x+w, y+h), (255, 0, 0), 2)   # Blue
 
for (x, y, w, h) in face2:
    cv2.rectangle(img2, (x, y), (x+w, y+h), (0, 255, 0), 2)   # Green
 
for (x, y, w, h) in face3:
    cv2.rectangle(img3, (x, y), (x+w, y+h), (0, 0, 255), 2)   # Red
 
for (x, y, w, h) in face4:
    cv2.rectangle(img4, (x, y), (x+w, y+h), (245, 148, 15), 2) # Orange
 
# ── 6. Display all results ────────────────────────────────────
cv2.imshow('Result1', img1)
cv2.imshow('Result2', img2)
cv2.imshow('Result3', img3)
cv2.imshow('Result4', img4)
cv2.waitKey(0)   # Press any key to close all windows
