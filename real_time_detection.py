
import numpy as np
import cv2
 
# ── 1. Load the cascade classifier ──────────────────────────
faceCascade = cv2.CascadeClassifier('Cascades/haarcascade_frontalface_default.xml')
 
# ── 2. Open the camera ───────────────────────────────────────
# 0 = default built-in webcam. Use 1 or 2 if you have multiple cameras.
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Set frame width  (property ID 3)
cap.set(4, 480)  # Set frame height (property ID 4)
 
# ── 3. Continuous detection loop ─────────────────────────────
while True:
    ret, img = cap.read()   # Read one frame from the camera
    # img = cv2.flip(img, 1)  # Uncomment to mirror horizontally
 
    # Convert current frame to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
 
    # Detect faces in the grayscale frame
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(20, 20)    # Ignore regions smaller than 20x20 pixels
    )
 
    # Draw rectangles around all detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray  = gray[y:y+h, x:x+w]   # Face region (grayscale)
        roi_color = img[y:y+h, x:x+w]    # Face region (color)
 
    # ── 4. Show the frame ─────────────────────────────────────
    cv2.imshow('video', img)
 
    # ── 5. Exit when ESC is pressed ───────────────────────────
    k = cv2.waitKey(30) & 0xff
    if k == 27:
        break
 
# ── 6. Release resources ─────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
