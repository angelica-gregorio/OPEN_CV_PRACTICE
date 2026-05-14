import cv2
import numpy as np
import os
 
# ── 1. Load the trained LBPH model ───────────────────────────
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer/trainer.yml')
 
# ── 2. Load the face detector ─────────────────────────────────
cascadePath = 'Cascades\haarcascade_frontalface_default.xml'
faceCascade = cv2.CascadeClassifier(cascadePath)
 
font = cv2.FONT_HERSHEY_SIMPLEX
 
# ── 3. Map numeric IDs to names ──────────────────────────────
# Index 0 is unused. Index 1 = first person registered, etc.
# IMPORTANT: Add one name per registered ID in the correct order.
names = ['None', 'Marcelo', 'Paula', 'Ilza', 'ben', 'W']
#         id=0    id=1       id=2     id=3    id=4   id=5
 
id = 0  # Current recognized ID
 
# ── 4. Open the camera ───────────────────────────────────────
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Width
cam.set(4, 480)  # Height
 
# Minimum face size to detect (10% of frame dimensions)
minW = 0.1 * cam.get(3)
minH = 0.1 * cam.get(4)
 
# ── 5. Recognition loop ───────────────────────────────────────
while True:
    ret, img = cam.read()
    # img = cv2.flip(img, -1)  # Uncomment if camera is upside down
 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
 
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(int(minW), int(minH)),
    )
 
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
 
        # Predict who this face belongs to
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
 
        # ── 6. Interpret the confidence score ─────────────────
        if confidence < 100:  # Score < 100 means a match was found
            id = names[id]
            confidence = '  {0}%'.format(round(100 - confidence))
        else:
            id = 'unknown'
            confidence = '  {0}%'.format(round(100 - confidence))
 
        # Display name above the rectangle
        cv2.putText(img, str(id),   (x+5, y-5),   font, 1, (255,255,255), 2)
        # Display confidence score below the rectangle
        cv2.putText(img, str(confidence), (x+5, y+h-5), font, 1, (255,255,0),  1)
 
    cv2.imshow('camera', img)
 
    k = cv2.waitKey(10) & 0xff
    if k == 27:  # ESC to quit
        break
 
# ── 7. Cleanup ───────────────────────────────────────────────
print('\n [INFO] Exiting Program and cleanup stuff')
cam.release()
cv2.destroyAllWindows()
